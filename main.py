import os
import re
import json
import logging
import time
import random
import uuid
import datetime
import google.cloud.logging
from google.cloud.logging.handlers import CloudLoggingHandler
from langchain_google_vertexai.chat_models import ChatVertexAI
from langchain_core.prompts import ChatPromptTemplate
from google.cloud import pubsub_v1, storage
from google.cloud.spanner_v1 import Client as SpannerClient
from google.cloud.spanner_v1.database import Database
import google.auth
import functions_framework
import pickle
import igraph as ig
from typing import Any, Dict, Optional, List, TypedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from google.cloud.spanner_v1.keyset import KeySet

from langgraph.graph import StateGraph, END

from .config import Config
from .llm_operations import LLMOperations

def get_chunk_content(database: Database, document_id: str, version_id: int, chapter_id: str, chunk_id: str) -> Optional[str]:
    """Fetches the content of a specific chunk from the TextChunks table."""
    with database.snapshot() as snapshot:
        keyset = KeySet(keys=[[document_id, version_id, chapter_id, chunk_id]])
        result = snapshot.read(
            table="TextChunks",
            columns=["Content"],
            keyset=keyset,
            limit=1
        )
        row = next(iter(result), None)
        if row:
            return row[0]
        return None

# --- Basic Setup ---
# Setup structured logging for Google Cloud Logging
if os.environ.get("LOCAL_DEBUG", "false").lower() == "true":
    logging.basicConfig(level=logging.DEBUG)
    logging.info("LOCAL_DEBUG is true. Logging to console.")
else:
    client = google.cloud.logging.Client()
    client.setup_logging(log_level=logging.DEBUG)
    logging.info("LOCAL_DEBUG is false. Logging to Cloud Logging.")

# --- Prompts ---
EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     '''
From the text below, extract entities and their relationships with extreme detail and verbosity. Your goal is to create a rich and comprehensive knowledge graph.

{previous_context}

**CRITICAL INSTRUCTIONS:**
1.  **Entity Consolidation:** Identify when multiple phrases in the text refer to the same real-world entity. Create a single entity for them.
2.  **Descriptive IDs:** You MUST create descriptive, human-readable IDs for all entities and relationships. For example, `person-john-doe`. You MUST NOT use generic, sequential IDs like `e1`, `e2`.
3.  **JSON Output:** Respond ONLY with a single, valid JSON object with two keys: "entities" and "relationships".

**Instructions for Extraction:**

**entities:**
- **id:** CRITICAL: Create a unique, descriptive, human-readable id. Use the canonical name for the ID. DO NOT use generic IDs like `e1`, `e2`.
- **type:** Assign a specific type (e.g., Person, Organization, Product).
- **properties:** Extract a comprehensive set of key-value pairs.
  - 'name': A synthetic, canonical, and concise name for the entity (e.g., "Red Riding Hood", "The Wolf").
  - 'text_reference': The exact phrase from the text that refers to this entity.
  - 'aliases': A list of other names or phrases from the text that also refer to this same entity (e.g., ["the girl", "the child"])
  - 'description': Provide a detailed description in English.

**relationships:**
- **id:** CRITICAL: Create a unique, descriptive id (e.g., 'person-john-doe-WORKS_FOR-organization-google'). DO NOT use generic IDs.
- **source:** The `id` of the source entity.
- **target:** The `id` of the target entity.
- **type:** Assign a descriptive type (e.g., WORKS_FOR, INVESTED_IN).
- **properties:**
  - 'confidence': A float score between 0.0 and 1.0.
  - 'description': A detailed explanation of the relationship. Summarize the meaning of the text that maps to the relationship itself, and add parts that enrich and complete the meaning.
'''),
    ("user",
     '''TEXT:
---
{text_chunk}
---

JSON:
''')
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Summarize the following text in one concise sentence:"),
    ("user", '''TEXT:
---
{text_chunk}
---

Summary:
''')
])

# --- Utility Functions ---
def extract_json_from_response(text: str) -> Dict[str, Any]:
    '''
    Extracts a JSON object from the model's text response, handling markdown and other prefixes.
    '''
    # Try to find markdown blocks and get the content inside
    match = re.search(r"```(json)?\s*({.*})```", text, re.DOTALL | re.IGNORECASE)
    if match:
        json_str = match.group(2).strip()
    else:
        # If no markdown, use the whole text
        json_str = text

    # Find the first '{' and the last '}' to isolate the JSON object
    start_index = json_str.find('{')
    end_index = json_str.rfind('}')

    if start_index != -1 and end_index != -1 and end_index > start_index:
        json_str = json_str[start_index : end_index + 1]
    else:
        logging.error(f"Could not find a valid JSON object in the response. Raw text: '{text}'")
        raise ValueError("No JSON object found in response")

    try:
        extracted_data = json.loads(json_str)
    except json.JSONDecodeError as e:
        logging.error(f"Failed to decode JSON. Raw text: '{json_str}'")
        raise ValueError("Invalid JSON format") from e

    if "entities" not in extracted_data or "relationships" not in extracted_data:
        raise ValueError("Invalid JSON schema: missing 'entities' or 'relationships' key")

    return extracted_data

def upsert_data(database: Database, entities: List[Dict[str, Any]], relationships: List[Dict[str, Any]], chunk_entity_links: List[tuple], batch_id: str):
    """Inserts or updates entities and relationships in Spanner."""

    def _upsert_data(transaction):
        entity_columns = ("EntityId", "Name", "Type", "Summary", "Properties", "batch_id")
        entity_values = []
        for entity in entities:
            properties = entity.get("properties", {})
            summary = properties.pop("description", None)
            name = entity.get("name")
            entity_values.append(
                (
                    entity["id"],
                    name,
                    entity["type"],
                    summary,
                    json.dumps(properties),
                    batch_id,
                )
            )
        if entity_values:
            transaction.insert_or_update(
                "Entities",
                columns=entity_columns,
                values=entity_values,
            )

        relationship_columns = ("SourceEid", "TargetEid", "Type", "Summary", "Properties", "Embedding", "cluster_embedding", "batch_id")
        relationship_values = []
        for rel in relationships:
            source_eid = rel.get("source")
            target_eid = rel.get("target")

            if not source_eid or not target_eid:
                logging.warning(f"Skipping relationship due to missing source or target: {rel}")
                continue

            properties = rel.get("properties", {})
            summary = properties.pop("description", None)
            embedding = rel.get("embedding")
            cluster_embedding = rel.get("cluster_embedding")

            relationship_values.append(
                (
                    source_eid,
                    target_eid,
                    rel["type"],
                    summary,
                    json.dumps(properties),
                    embedding,
                    cluster_embedding,
                    batch_id,
                )
            )
        if relationship_values:
            transaction.insert_or_update(
                "Relationships",
                columns=relationship_columns,
                values=relationship_values,
            )

        chunk_entity_link_columns = ("DocumentId", "VersionId", "ChapterId", "ChunkId", "EntityId")
        if chunk_entity_links:
            transaction.insert(
                "ChunkEntityLinks",
                columns=chunk_entity_link_columns,
                values=chunk_entity_links,
            )

    database.run_in_transaction(_upsert_data)
    logging.info(f"Upserted {len(entities)} entities and {len(relationships)} relationships into Spanner.")

def insert_processed_chunk(database: Database, batch_id: str, chunk_id: str):
    """Inserts a record into the ProcessedChunks table."""

    def _insert_processed_chunk_in_transaction(transaction):
        transaction.insert(
            "ProcessedChunks",
            columns=["batch_id", "ChunkId"],
            values=[[batch_id, chunk_id]],
        )

    database.run_in_transaction(_insert_processed_chunk_in_transaction)
    logging.info(f"Inserted processed chunk record for batch {batch_id}, chunk {chunk_id}.")


# --- LangGraph State Definition ---

class GraphState(TypedDict):
    request_json: Dict[str, Any]
    text_chunk: str
    batch_id: str
    chunk_number: int
    total_chunks: int
    
    sentences: List[str]
    sentence_results: List[Dict[str, Any]]
    merged_data: Dict[str, Any]
    
    # Clients and Config
    llm_json: ChatVertexAI
    llm_text: ChatVertexAI
    llm_ops: LLMOperations
    spanner_client: SpannerClient
    gcp_project: str
    spanner_instance_id: str
    spanner_database_id: str

# --- LangGraph Node Definitions ---

def split_text_node(state: GraphState) -> Dict[str, Any]:
    """Splits the input text chunk into sentences."""
    logging.info("Node: split_text_node")
    text_chunk = state["text_chunk"]
    sentences = re.split(r'(?<=[.!?])\s+', text_chunk)
    sentences = [s.strip() for s in sentences if s.strip()]
    logging.info(f"Split text into {len(sentences)} sentences.")
    return {"sentences": sentences}

def extraction_mapper(sentence_and_state: tuple[str, GraphState]) -> Dict[str, Any]:
    """
    A mapper function that calls the LLM for a single sentence.
    This is designed to be run in parallel for all sentences.
    """
    sentence, state = sentence_and_state
    logging.info(f"Processing sentence: {sentence[:80]}...")
    
    prompt_input = {"text_chunk": sentence, "previous_context": ""} # Context handling simplified for parallel runs
    llm_json = state["llm_json"]
    max_retries = 5
    
    current_prompt_template = EXTRACTION_PROMPT
    
    for attempt in range(max_retries):
        try:
            extraction_chain = current_prompt_template | llm_json
            llm_response = extraction_chain.invoke(prompt_input)
            return extract_json_from_response(llm_response.content)
        except (json.JSONDecodeError, ValueError) as e:
            logging.warning(f"Failed to get valid JSON for sentence on attempt {attempt + 1}/{max_retries}: {e}.")
            if attempt < max_retries - 1:
                invalid_output = llm_response.content if 'llm_response' in locals() else "N/A"
                sanitized_error = str(e).replace('{', '').replace('}', '')
                sanitized_output = str(invalid_output).replace('{', '').replace('}', '')
                
                correction_message = (
                    "The previous JSON output was invalid. "
                    "Please regenerate the JSON, ensuring it is valid and adheres to the specified schema."
                )
                
                correction_prompt_template = ChatPromptTemplate.from_messages([
                    ("system", correction_message),
                    ("user", "TEXT:\n---\n{text_chunk}\n---\n\nJSON:\n")
                ])
                current_prompt_template = correction_prompt_template
                time.sleep(1 * (2 ** attempt))
            else:
                logging.error(f"Failed to get valid JSON for sentence after {max_retries} attempts.")
                return {"entities": [], "relationships": []}
    return {"entities": [], "relationships": []}

def parallel_extraction_node(state: GraphState) -> Dict[str, Any]:
    """
    Processes all sentences in parallel using the extraction_mapper.
    """
    logging.info("Node: parallel_extraction_node")
    
    sentences = state["sentences"]
    results = []
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        # Create a list of tuples, each containing a sentence and the state
        tasks = [(sentence, state) for sentence in sentences]
        
        future_to_sentence = {executor.submit(extraction_mapper, task): task[0] for task in tasks}
        for future in as_completed(future_to_sentence):
            sentence = future_to_sentence[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as exc:
                logging.error(f'Sentence "{sentence}" generated an exception: {exc}')
                results.append({"entities": [], "relationships": []}) 
                
    logging.info(f"Finished parallel extraction for {len(sentences)} sentences.")
    return {"sentence_results": results}

def merge_results_node(state: GraphState) -> Dict[str, Any]:
    logging.info("Node: merge_results_node")
    
    merged_data = {"entities": [], "relationships": []}
    entity_map = {} # Map descriptive_id to a new entity object with a uuid
    descriptive_to_uuid = {} # Map descriptive_id to uuid

    for result in state["sentence_results"]:
        for entity in result.get("entities", []):
            descriptive_id = entity.get("id")
            if not descriptive_id:
                logging.warning(f"Skipping entity due to missing 'id' key during merge: {entity}")
                continue

            if descriptive_id in entity_map:
                # Duplicate descriptive ID found, merge properties and aliases
                existing_entity = entity_map[descriptive_id]
                new_properties = entity.get("properties", {})
                existing_entity["properties"].update(new_properties)

                # Merge aliases
                existing_aliases = set(existing_entity["properties"].get("aliases", []))
                new_aliases = set(new_properties.get("aliases", []))
                if "text_reference" in new_properties:
                    existing_aliases.add(new_properties["text_reference"])
                
                existing_entity["properties"]["aliases"] = sorted(list(existing_aliases.union(new_aliases)))

            else:
                # New entity, create a new entity object with a uuid
                new_uuid = str(uuid.uuid4())
                new_entity = {
                    "id": new_uuid,
                    "name": descriptive_id,
                    "type": entity.get("type"),
                    "properties": entity.get("properties", {})
                }
                entity_map[descriptive_id] = new_entity
                descriptive_to_uuid[descriptive_id] = new_uuid
                merged_data["entities"].append(new_entity)
        
        for relationship in result.get("relationships", []):
            source_descriptive_id = relationship.get("source")
            target_descriptive_id = relationship.get("target")

            if source_descriptive_id in descriptive_to_uuid and target_descriptive_id in descriptive_to_uuid:
                relationship["source"] = descriptive_to_uuid[source_descriptive_id]
                relationship["target"] = descriptive_to_uuid[target_descriptive_id]
                merged_data["relationships"].append(relationship)
            else:
                logging.warning(f"Skipping relationship due to missing entity: {relationship}")

    # Post-processing to remove duplicate relationships
    unique_relationships = []
    seen_relationships = set()
    for rel in merged_data["relationships"]:
        rel_tuple = (rel.get("source"), rel.get("target"), rel.get("type"))
        if rel_tuple not in seen_relationships:
            unique_relationships.append(rel)
            seen_relationships.add(rel_tuple)
    merged_data["relationships"] = unique_relationships

    state["merged_data"] = merged_data
    logging.info(f"Merged results: {len(merged_data['entities'])} entities, {len(merged_data['relationships'])} relationships.")
    return {"merged_data": merged_data}

def final_processing_node(state: GraphState) -> Dict[str, Any]:
    """
    Performs the final steps after extraction and merging.
    """
    logging.info("Node: final_processing_node")
    
    extracted_data = state["merged_data"]
    llm_text = state["llm_text"]
    llm_ops = state["llm_ops"]
    batch_id = state["batch_id"]
    chunk_number = state["chunk_number"]
    text_chunk = state["text_chunk"]
    spanner_client = state["spanner_client"]
    spanner_instance_id = state["spanner_instance_id"]
    spanner_database_id = state["spanner_database_id"]
    gcp_project = state["gcp_project"]
    total_chunks = state["total_chunks"]


    # Generate summary for the chunk
    summary_chain = SUMMARY_PROMPT | llm_text
    summary_response = summary_chain.invoke({"text_chunk": text_chunk})
    chunk_summary = str(summary_response.content)

    # Create "Chunk" and "Community" entities
    chunk_entity_id = str(uuid.uuid4())
    extracted_data["entities"].append({
        "id": chunk_entity_id,
        "name": f"chunk-{batch_id}-{chunk_number}",
        "type": "Chunk",
        "properties": {
            "original_text": text_chunk,
            "summary": chunk_summary,
            "chunk_number": chunk_number
        }
    })
    community_entity_id = str(uuid.uuid4())
    extracted_data["entities"].append({
        "id": community_entity_id,
        "name": f"community-{batch_id}",
        "type": "Community",
        "properties": {
            "description": f"Community entity for batch {batch_id}"
        }
    })

    # Generate embeddings
    extracted_data = llm_ops.generate_embeddings(extracted_data)

    # Local debug: dump final graph to JSON
    if os.environ.get("LOCAL_DEBUG", "false").lower() == "true":
        logging.info("LOCAL_DEBUG is true. Dumping final graph to worker_output.json")
        try:
            # Create a copy for modification
            dump_data = json.loads(json.dumps(extracted_data))

            # Modify embeddings for logging
            for entity in dump_data.get('entities', []):
                for key in ['embedding', 'cluster_embedding', 'retrieval_document_embedding']:
                    if key in entity:
                        if entity[key] is not None and len(entity[key]) > 0:
                            entity[key] = "valorizzato"
                        else:
                            entity[key] = "non valorizzato"
            
            for relationship in dump_data.get('relationships', []):
                if 'embedding' in relationship:
                    if relationship['embedding'] is not None and len(relationship['embedding']) > 0:
                        relationship['embedding'] = "valorizzato"
                    else:
                        relationship['embedding'] = "non valorizzato"

            with open("worker_output.json", "w") as f:
                json.dump(dump_data, f, indent=2)
            logging.info("Successfully dumped final graph to worker_output.json")
        except Exception as e:
            logging.error(f"Failed to dump graph to JSON: {e}", exc_info=True)

    if os.environ.get("LOCAL_DEBUG", "false").lower() == "true":
        logging.info("--- Entities (first 5) ---")
        for i, entity in enumerate(extracted_data["entities"][:5]):
            logging.info(f"  {i+1}. ID: {entity.get('id')}, Type: {entity.get('type')}, Properties: {entity.get('properties')}")
        logging.info("--- Relationships (first 5) ---")
        for i, rel in enumerate(extracted_data["relationships"][:5]):
            logging.info(f"  {i+1}. Source: {rel.get('source')}, Target: {rel.get('target')}, Type: {rel.get('type')}, Properties: {rel.get('properties')}")

    # Log the credentials being used
    try:
        credentials, project_id = google.auth.default()
        if hasattr(credentials, 'service_account_email'):
            logging.info(f"Connecting to Spanner with service account: {credentials.service_account_email}")
        else:
            logging.info("Connecting to Spanner with user credentials.")
    except Exception as e:
        logging.warning(f"Could not determine credentials: {e}")

    # Create relationships to Chunk entity
    for entity in extracted_data["entities"]:
        if entity["id"] != chunk_entity_id:
            extracted_data["relationships"].append({
                "source": entity["id"],
                "target": chunk_entity_id,
                "type": "PART_OF",
                "properties": {"weight": 1.0, "description": "Entity is part of this text chunk."}
            })

    # Insert data into Spanner
    instance = spanner_client.instance(spanner_instance_id)
    database = instance.database(spanner_database_id)

    document_id = state["request_json"].get("document_id")
    version_id = state["request_json"].get("version_id")
    chapter_id = state["request_json"].get("chapter_id")
    chunk_id = state["request_json"].get("chunk_id")

    chunk_entity_links = []
    for entity in extracted_data.get("entities", []):
        entity_id = entity.get("id")
        if entity_id:
            chunk_entity_links.append(
                (document_id, version_id, chapter_id, chunk_id, entity_id)
            )

    upsert_data(database, extracted_data.get("entities", []), extracted_data.get("relationships", []), chunk_entity_links, batch_id)

    insert_processed_chunk(database, batch_id, chunk_id)



    # Publish a message to the consolidation topic
    publisher = pubsub_v1.PublisherClient()
    topic_path = publisher.topic_path(gcp_project, Config.CONSOLIDATION_TOPIC)
    
    message_data = {
        "batch_id": batch_id,
        "chunk_number": chunk_number,
        "total_chunks": total_chunks,
    }
    
    future = publisher.publish(
        topic_path,
        data=json.dumps(message_data).encode("utf-8"),
    )
    
    future.result()
    logging.info(f"Published message to {topic_path} for chunk {chunk_number}")

    return {}


# --- Graph Definition ---
workflow = StateGraph(GraphState)
workflow.add_node("split_text", split_text_node)
workflow.add_node("parallel_extraction", parallel_extraction_node)
workflow.add_node("merge_results", merge_results_node)
workflow.add_node("final_processing", final_processing_node)

workflow.set_entry_point("split_text")
workflow.add_edge("split_text", "parallel_extraction")
workflow.add_edge("parallel_extraction", "merge_results")
workflow.add_edge("merge_results", "final_processing")
workflow.add_edge("final_processing", END)

app = workflow.compile()

# --- Main Worker Function ---

@functions_framework.http
def worker(request: Any) -> tuple[str, int]:
    try:
        # 1. Parse request
        data_str = request.get_data(as_text=True)
        if not data_str:
            logging.error("Request body is empty.")
            return "Bad Request: Empty body", 400
        request_json = json.loads(data_str)

        document_id = request_json.get("document_id")
        version_id = request_json.get("version_id")
        chapter_id = request_json.get("chapter_id")
        chunk_id = request_json.get("chunk_id")
        batch_id = request_json.get("batch_id")
        total_chunks = request_json.get("total_chunks")
        chunk_number = request_json.get("chunk_number", 0)

        if not all([document_id, version_id, chapter_id, chunk_id, batch_id, total_chunks is not None]):
            return "Bad Request: Missing required fields", 400

        # 2. Initialize clients and config
        gcp_project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("GCP_LOCATION", "europe-west1")
        spanner_instance_id = os.environ.get("SPANNER_INSTANCE_ID")
        spanner_database_id = os.environ.get("SPANNER_DATABASE_ID")
        llm_model_name = os.environ.get("LLM_MODEL_NAME", "gemini-2.5-flash")

        if not all([gcp_project, spanner_instance_id, spanner_database_id]):
            logging.critical("FATAL: Missing critical environment variables.")
            return "ERROR: Configuration missing", 500

        spanner_client = SpannerClient(project=gcp_project)
        instance = spanner_client.instance(spanner_instance_id)
        database = instance.database(spanner_database_id)

        text_chunk = get_chunk_content(database, document_id, version_id, chapter_id, chunk_id)
        if not text_chunk:
            logging.error(f"Chunk not found for document_id={document_id}, version_id={version_id}, chapter_id={chapter_id}, chunk_id={chunk_id}")
            return "Not Found: Chunk not found", 404

        llm_json = ChatVertexAI(
            project=Config.GCP_PROJECT,
            location=location,
            model_name=llm_model_name,
            max_output_tokens=8192,
            generation_config={"response_mime_type": "application/json"}
        )
        llm_text = ChatVertexAI(
            project=Config.GCP_PROJECT,
            location=location,
            model_name=llm_model_name,
            temperature=0.5,
            max_output_tokens=2048
        )
        llm_ops = LLMOperations(llm_text)


        # 3. Prepare initial state
        initial_state = {
            "request_json": request_json,
            "text_chunk": text_chunk,
            "batch_id": batch_id,
            "chunk_number": chunk_number,
            "total_chunks": total_chunks,
            "llm_json": llm_json,
            "llm_text": llm_text,
            "llm_ops": llm_ops,
            "spanner_client": spanner_client,
            "gcp_project": gcp_project,
            "spanner_instance_id": spanner_instance_id,
            "spanner_database_id": spanner_database_id,
        }

        # 4. Invoke the graph
        app.invoke(initial_state)

        logging.info(f"Worker finished successfully for batch {batch_id}, chunk {chunk_number}.")
        return "OK", 200

    except json.JSONDecodeError as e:
        logging.error(f"Failed to decode JSON from request body: {e}")
        return "Bad Request: Invalid JSON", 400
    except Exception as e:
        logging.error(f"An unexpected error occurred in worker: {e}", exc_info=True)
        return "Internal Server Error", 500