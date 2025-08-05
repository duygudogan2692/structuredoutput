import asyncio
import csv
from azure.search.documents.indexes.models import KnowledgeAgent, KnowledgeAgentAzureOpenAIModel, KnowledgeAgentTargetIndex, AzureOpenAIVectorizerParameters
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.agent import KnowledgeAgentRetrievalClient
from azure.search.documents.agent.models import KnowledgeAgentRetrievalRequest, KnowledgeAgentMessage, KnowledgeAgentMessageTextContent, KnowledgeAgentIndexParams
from azure.core.credentials import AzureKeyCredential
from azure.storage.blob import BlobServiceClient
from openai import AzureOpenAI
import semantic_kernel as sk
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.prompt_template.input_variable import InputVariable
from semantic_kernel.prompt_template.prompt_template_config import PromptTemplateConfig
from semantic_kernel.functions import KernelArguments
from dotenv import load_dotenv
import textwrap
import json
import os
import re

load_dotenv(override=True)

# Configuration for Azure OpenAI and Azure Search
answer_model = os.getenv("ANSWER_MODEL", "gpt-4.1")
azure_openai_endpoint = f"https://{os.getenv('AZURE_OPENAI_SERVICE')}.openai.azure.com/"
azure_openai_gpt_deployment = os.getenv("AZURE_OPENAI_GPT_DEPLOYMENT")
azure_openai_gpt_model = os.getenv("AZURE_OPENAI_GPT_MODEL")
azure_openai_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-14")
azure_openai_embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
azure_openai_embedding_model = os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
openai_key = os.getenv("AZURE_OPENAI_API_KEY")

# Configuration for Azure Search
search_endpoint = f"https://{os.getenv('AZURE_SEARCH_SERVICE')}.search.windows.net"
index_name = os.getenv("AZURE_SEARCH_INDEX")
search_key = os.getenv("AZURE_SEARCH_SERVICE_KEY")

# Configuration for Azure Blob Storage
blob_connection_string = os.getenv("AZURE_BLOB_CONNECTION_STRING")
blob_container_name = os.getenv("AZURE_BLOB_CONTAINER", "product-reviews")

# General configuration
agent_name = os.getenv("AZURE_SEARCH_AGENT_NAME", "search-agent")

# Validate required environment variables
required_env_vars = {
    "AZURE_OPENAI_SERVICE": os.getenv("AZURE_OPENAI_SERVICE"),
    "AZURE_OPENAI_GPT_DEPLOYMENT": azure_openai_gpt_deployment,
    "AZURE_OPENAI_GPT_MODEL": azure_openai_gpt_model,
    "AZURE_OPENAI_API_KEY": openai_key,
    "AZURE_SEARCH_SERVICE": os.getenv("AZURE_SEARCH_SERVICE"),
    "AZURE_SEARCH_INDEX": index_name,
    "AZURE_SEARCH_SERVICE_KEY": search_key,
    "AZURE_STORAGE_CONNECTION_STRING": blob_connection_string
}

missing_vars = [var for var, value in required_env_vars.items() if not value]
if missing_vars:
    print(f"Error: Missing required environment variables: {', '.join(missing_vars)}")
    print("Please check your .env file and ensure all required variables are set.")
    for var in missing_vars:
        print(f"  - {var}")
    exit(1)
else:
    print("All required environment variables are present.")

# Debug: Print configuration values (remove in production)
print(f"Search Service: {os.getenv('AZURE_SEARCH_SERVICE')}")
print(f"Search Index: {index_name}")
print(f"OpenAI Service: {os.getenv('AZURE_OPENAI_SERVICE')}")
print(f"Deployment: {azure_openai_gpt_deployment}")
print(f"Blob Container: {blob_container_name}")
print(f"Search API Key loaded: {'Yes' if search_key else 'No'}")
print(f"OpenAI API Key loaded: {'Yes' if openai_key else 'No'}")
print(f"Blob Connection String loaded: {'Yes' if blob_connection_string else 'No'}")

# Schema definition for structured output
schema = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "product_name": {"type": "string"},
            "purchase_date": {"type": "string", "format": "date"},
            "customer_review": {"type": "string"},
        },
        "required": ["product_name", "purchase_date", "customer_review"],
    },
}

# Prompt template for structured output extraction
structured_prompt_text = """
Extract ALL product review entries from the content below. Return as a complete JSON array.
IMPORTANT: Do not truncate or cut off the response. Include every single product review found.

For each entry, extract:
- product_name: exact product name 
- purchase_date: date in YYYY-MM-DD format
- customer_review: concise review (max 100 characters)

Content:
{{$input}}

Return complete JSON array only, no other text. Ensure all entries are included:
{{$schema}}
"""

prompt_config = PromptTemplateConfig(
    template=structured_prompt_text,
    name="extract_structured_product_review_data",
    template_format="semantic-kernel",
    input_variables=[
        InputVariable(name="input", description="The raw text to parse", is_required=True),
        InputVariable(name="schema", description="JSON schema for output", is_required=True)
    ]
)

class AgenticStructuredRetrieval:
    """
    Combined class that uses Azure Knowledge Agent for retrieval and Semantic Kernel for structured output
    """
    
    def __init__(self):
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.index_client = None
        self.agent_client = None
        self.kernel = None
        self.openai_client = None
        self.blob_service_client = None
        self._setup_clients()
    
    def _setup_clients(self):
        """Initialize all required Azure clients"""
        try:
            # Initialize clients for Azure Search and Azure OpenAI
            self.index_client = SearchIndexClient(
                endpoint=search_endpoint,
                credential=AzureKeyCredential(search_key)
            )

            self.openai_client = AzureOpenAI(
                azure_endpoint=azure_openai_endpoint,
                api_key=openai_key,
                api_version=azure_openai_api_version
            )
            
            # Initialize Azure Blob Storage client
            if blob_connection_string:
                self.blob_service_client = BlobServiceClient.from_connection_string(blob_connection_string)
                print("Azure Blob Storage client initialized successfully")
            else:
                print("Warning: No blob connection string provided, files will be saved locally")
            
            # Setup Semantic Kernel
            self.kernel = sk.Kernel()
            
            # Add Azure OpenAI chat completion service
            azure_openai_service = AzureChatCompletion(
                service_id="azure-openai-gpt4",
                deployment_name=azure_openai_gpt_deployment,
                endpoint=azure_openai_endpoint,
                api_key=openai_key
            )
            self.kernel.add_service(azure_openai_service)
            
            print("All clients initialized successfully")
            
        except Exception as e:
            print(f"Error initializing clients: {e}")
            raise
    
    def _create_knowledge_agent(self):
        """Create or update the knowledge agent"""
        try:
            agent = KnowledgeAgent(
                name=agent_name,
                models=[
                    KnowledgeAgentAzureOpenAIModel(
                        azure_open_ai_parameters=AzureOpenAIVectorizerParameters(
                            resource_url=azure_openai_endpoint,
                            deployment_name=azure_openai_gpt_deployment,
                            model_name=azure_openai_gpt_model,
                            api_key=openai_key
                        )
                    )
                ],
                target_indexes=[
                    KnowledgeAgentTargetIndex(
                        index_name=index_name,
                        default_reranker_threshold=1.4
                    )
                ],
            )

            self.index_client.create_or_update_agent(agent)
            print(f"Knowledge agent '{agent_name}' created or updated successfully")
            
            # Create the knowledge agent retrieval client
            self.agent_client = KnowledgeAgentRetrievalClient(
                endpoint=search_endpoint, 
                agent_name=agent_name, 
                credential=AzureKeyCredential(search_key)
            )
            
        except Exception as e:
            print(f"Error creating knowledge agent: {e}")
            raise
    
    def _delete_knowledge_agent(self):
        """Clean up the knowledge agent"""
        try:
            self.index_client.delete_agent(agent_name)
            print(f"Knowledge agent '{agent_name}' deleted successfully")
        except Exception as e:
            print(f"Error deleting knowledge agent: {e}")
    
    async def _extract_structured_data_from_content(self, content):
        """Use Semantic Kernel to extract structured data from retrieved content"""
        try:
            print(f"Processing content length: {len(content)} characters")
            
            # If content is very long, process in chunks to avoid truncation
            max_chunk_size = 600  # Reduce chunk size significantly to avoid LLM truncation
            if len(content) > max_chunk_size:
                print(f"Content is long ({len(content)} chars), processing in chunks...")
                
                # Split content into logical chunks by looking for numbered entries
                chunks = []
                
                # First try to split by numbered entries (looking for pattern like "1. Product name")
                import re
                # More flexible pattern to catch numbered entries
                entry_patterns = [
                    r'\n(\d+\.\s+[^.]+\.)',  # Pattern: "1. Product name."
                    r'\n(\d+\.\s+)',         # Pattern: "1. "
                    r'(\d+\.\s+[^.]+\.)',    # Pattern without newline: "1. Product name."
                ]
                
                entries = []
                for pattern in entry_patterns:
                    entries = re.split(pattern, content)
                    if len(entries) > 3:  # Need more than just 2-3 splits to be meaningful
                        print(f"Successfully split using pattern: {pattern}")
                        break
                
                # If we found numbered entries, process them
                if len(entries) > 3:
                    print(f"Found {len(entries)} split parts from numbered entries")
                    current_chunk = ""
                    
                    for i, entry in enumerate(entries):
                        if not entry.strip():  # Skip empty entries
                            continue
                            
                        # For numbered entries, ensure proper formatting
                        if re.match(r'^\d+\.\s+', entry.strip()):
                            entry = entry.strip()
                        
                        if len(current_chunk + entry) > max_chunk_size and current_chunk:
                            chunks.append(current_chunk.strip())
                            current_chunk = entry
                        else:
                            current_chunk += "\n\n" + entry if current_chunk else entry
                    
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                else:
                    print("Numbered entries not found, trying simple chunk splitting...")
                    # Fall back to simple chunk splitting with overlap
                    chunk_overlap = 100  # Add some overlap to avoid losing data
                    current_pos = 0
                    
                    while current_pos < len(content):
                        # Find a good breaking point (try to break at sentence/paragraph boundaries)
                        end_pos = min(current_pos + max_chunk_size, len(content))
                        
                        # Try to find a natural break point
                        if end_pos < len(content):
                            # Look for paragraph breaks
                            last_paragraph = content.rfind('\n\n', current_pos, end_pos)
                            if last_paragraph > current_pos:
                                end_pos = last_paragraph
                            else:
                                # Look for sentence breaks
                                last_sentence = content.rfind('. ', current_pos, end_pos)
                                if last_sentence > current_pos:
                                    end_pos = last_sentence + 1
                        
                        chunk = content[current_pos:end_pos].strip()
                        if chunk:
                            chunks.append(chunk)
                        
                        # Move to next chunk with overlap
                        current_pos = max(end_pos - chunk_overlap, current_pos + 1)
                        if current_pos >= len(content):
                            break
                
                print(f"Split content into {len(chunks)} chunks")
                
                # Process each chunk and combine results
                all_results = []
                for i, chunk in enumerate(chunks):
                    print(f"Processing chunk {i+1}/{len(chunks)} ({len(chunk)} chars)")
                    chunk_result = await self._process_single_chunk(chunk)
                    
                    if isinstance(chunk_result, list):
                        all_results.extend(chunk_result)
                    elif isinstance(chunk_result, dict) and "error" not in chunk_result:
                        all_results.append(chunk_result)
                
                print(f"Combined results from all chunks: {len(all_results)} records")
                return all_results
            else:
                # Process single chunk
                return await self._process_single_chunk(content)
                
        except Exception as e:
            print(f"Error in structured data extraction: {e}")
            return {"error": f"Error in extract_structured_data: {str(e)}"}
    
    async def _process_single_chunk(self, content):
        """Process a single chunk of content"""
        try:
            # Create function from prompt
            function = self.kernel.add_function(
                plugin_name="ProductReviewPlugin",
                function_name="ExtractStructuredProductReviews",
                prompt_template_config=prompt_config
            )

            # Prepare arguments
            arguments = KernelArguments(
                input=content,
                schema=json.dumps(schema)
            )

            # Invoke function
            result = await self.kernel.invoke(function, arguments)
            
            # Parse the result - handle ChatMessageContent properly
            if result and hasattr(result, 'value'):
                result_value = result.value
                
                # Handle different types of result values
                result_text = None
                
                if hasattr(result_value, 'inner_content'):
                    if hasattr(result_value.inner_content, 'choices') and result_value.inner_content.choices:
                        result_text = result_value.inner_content.choices[0].message.content
                    else:
                        result_text = str(result_value)
                elif hasattr(result_value, 'content'):
                    result_text = result_value.content
                elif isinstance(result_value, str):
                    result_text = result_value
                else:
                    result_text = str(result_value)
                
                # Additional check if we still have a ChatMessageContent object string representation
                if result_text and "[ChatMessageContent(" in result_text:
                    # Parse it manually from the string representation
                    print("Detected ChatMessageContent string, extracting content...")
                    # Look for the content within ChatCompletionMessage
                    pattern = r"ChatCompletionMessage\(content='([^']*?)'"
                    match = re.search(pattern, result_text, re.DOTALL)
                    if match:
                        extracted_content = match.group(1)
                        # Handle escaped characters
                        result_text = extracted_content.replace('\\n', '\n').replace('\\"', '"').replace("\\'", "'").replace('\\\\', '\\')
                        print(f"Successfully extracted content from ChatMessageContent")
                    else:
                        # Try another pattern for different message formats
                        pattern = r'content="(.*?)"(?=,\s*role=|,\s*refusal=|$)'
                        match = re.search(pattern, result_text, re.DOTALL)
                        if match:
                            extracted_content = match.group(1)
                            result_text = extracted_content.replace('\\n', '\n').replace('\\"', '"').replace('\\\\', '\\')
                            print(f"Successfully extracted content with fallback pattern")
                        else:
                            print("Warning: Could not extract content from ChatMessageContent string")
                
                print(f"Final result text preview: {result_text[:200]}...")
                
                try:
                    # Clean up the result text - handle markdown formatting but preserve JSON structure
                    clean_text = result_text.strip()
                    
                    # Remove markdown code blocks if present
                    if clean_text.startswith('```json'):
                        clean_text = clean_text.replace('```json', '').replace('```', '').strip()
                    elif clean_text.startswith('```'):
                        clean_text = clean_text.replace('```', '').strip()
                    
                    print(f"After markdown cleanup: {clean_text[:200]}...")
                    
                    # Try to parse the JSON directly first
                    try:
                        # Attempt direct parsing
                        parsed_result = json.loads(clean_text)
                        if isinstance(parsed_result, list):
                            print(f"Successfully parsed JSON directly with {len(parsed_result)} items")
                            return parsed_result
                        else:
                            print("Parsed result is not a list, treating as single item")
                            return [parsed_result] if parsed_result else []
                    except json.JSONDecodeError:
                        print("Direct JSON parsing failed, trying regex extraction...")
                    
                    # Try to find and extract just the JSON array part using regex
                    # First try to find complete JSON array
                    json_match = re.search(r'\[.*?\]', clean_text, re.DOTALL)
                    
                    # If no complete array found, look for incomplete array that starts with [
                    if not json_match:
                        json_match = re.search(r'\[.*', clean_text, re.DOTALL)
                        if json_match:
                            print("Found incomplete JSON array, attempting to process...")
                    
                    if json_match:
                        json_part = json_match.group(0)
                        print(f"Found JSON content: {json_part[:200]}...")
                        
                        # Check if the JSON appears to be truncated
                        is_truncated = not json_part.rstrip().endswith(']')
                        if is_truncated:
                            print("Detected truncated JSON, attempting to complete it...")
                            
                            # Handle unterminated strings
                            if json_part.count('"') % 2 != 0:
                                print("Detected unterminated string, fixing...")
                                # Find the last properly quoted field
                                last_quote = json_part.rfind('"')
                                if last_quote != -1:
                                    # Check if this is an opening quote or closing quote
                                    # Count quotes before this position
                                    quotes_before = json_part[:last_quote].count('"')
                                    if quotes_before % 2 == 0:  # This is an opening quote, need to close it
                                        # Find a good place to end the string
                                        truncated_text = json_part[last_quote + 1:]
                                        # Look for word boundaries to truncate cleanly
                                        words = truncated_text.split()
                                        if len(words) > 1:
                                            # Take first few words and close properly
                                            clean_text = ' '.join(words[:3]) + '..."'
                                        else:
                                            clean_text = truncated_text[:20] + '..."'
                                        
                                        json_part = json_part[:last_quote + 1] + clean_text
                                        print(f"Fixed unterminated string: ...{json_part[-100:]}")
                            
                            # Try to find the last complete object
                            last_complete_object = json_part.rfind('}')
                            if last_complete_object != -1:
                                # Cut off at the last complete object and close the array
                                json_part = json_part[:last_complete_object + 1] + '\n]'
                                print(f"Completed truncated JSON: {json_part[-100:]}")
                            else:
                                # If no complete object found, try to close current object
                                json_part = json_part.rstrip() + '\n  }\n]'
                                print(f"Added closing braces: {json_part[-100:]}")
                        
                        # Try to parse the extracted JSON
                        try:
                            parsed_result = json.loads(json_part)
                            print(f"Successfully parsed extracted JSON with {len(parsed_result)} items")
                            return parsed_result if isinstance(parsed_result, list) else []
                        except json.JSONDecodeError as inner_je:
                            print(f"Failed to parse extracted JSON: {inner_je}")
                            
                            # Clean up common issues and try again
                            cleaned_json = json_part.replace('\n', ' ').replace('\r', '').replace('\t', ' ')
                            cleaned_json = re.sub(r'\s+', ' ', cleaned_json)
                            
                            # Handle incomplete JSON by trying to fix common issues
                            if cleaned_json.count('"') % 2 != 0:  # Odd number of quotes
                                print("Warning: Detected unterminated string, attempting to fix...")
                                # Find the last properly closed object
                                last_complete = cleaned_json.rfind('"}')
                                if last_complete != -1:
                                    cleaned_json = cleaned_json[:last_complete + 2] + ']'
                                    print(f"Fixed JSON: {cleaned_json[:200]}...")
                                else:
                                    # Try to find last complete object without quote issues
                                    last_brace = cleaned_json.rfind('}')
                                    if last_brace != -1:
                                        cleaned_json = cleaned_json[:last_brace + 1] + ']'
                            
                            try:
                                parsed_result = json.loads(cleaned_json)
                                print(f"Successfully parsed cleaned JSON with {len(parsed_result)} items")
                                return parsed_result if isinstance(parsed_result, list) else []
                            except json.JSONDecodeError:
                                print("All JSON parsing attempts failed, falling back to manual extraction")
                                raise inner_je
                    else:
                        print("No JSON array pattern found in content")
                        print(f"Clean text preview: {clean_text[:300]}...")
                        raise json.JSONDecodeError("No JSON array found", clean_text, 0)
                        
                except json.JSONDecodeError as je:
                    print(f"JSON decode error: {je}")
                    
                    # Try to extract partial data manually
                    try:
                        print("Attempting manual extraction of product data...")
                        
                        # Try multiple patterns to catch variations in formatting
                        patterns = [
                            # Standard format with quotes
                            r'"product_name":\s*"([^"]*)",\s*"purchase_date":\s*"([^"]*)",\s*"customer_review":\s*"([^"]*)"',
                            # Format with escaped quotes in review
                            r'"product_name":\s*"([^"]*)",\s*"purchase_date":\s*"([^"]*)",\s*"customer_review":\s*"((?:[^"\\]|\\.)*)"',
                            # More flexible spacing
                            r'"product_name"\s*:\s*"([^"]*)",?\s*"purchase_date"\s*:\s*"([^"]*)",?\s*"customer_review"\s*:\s*"([^"]*)"',
                        ]
                        
                        manual_result = []
                        
                        for pattern in patterns:
                            matches = re.findall(pattern, result_text, re.DOTALL)
                            if matches:
                                print(f"Pattern matched: found {len(matches)} records")
                                for match in matches:
                                    # Clean up the extracted data
                                    product_name = match[0].strip()
                                    purchase_date = match[1].strip()
                                    customer_review = match[2].strip()
                                    
                                    # Handle escaped characters in review
                                    customer_review = customer_review.replace('\\"', '"').replace('\\n', '\n').replace('\\\\', '\\')
                                    
                                    manual_result.append({
                                        "product_name": product_name,
                                        "purchase_date": purchase_date,
                                        "customer_review": customer_review
                                    })
                                break  # Use the first pattern that works
                        
                        if manual_result:
                            print(f"Successfully manually extracted {len(manual_result)} records")
                            return manual_result
                        else:
                            print("No patterns matched for manual extraction")
                            
                    except Exception as manual_error:
                        print(f"Manual extraction failed: {manual_error}")
                    
                    return {
                        "error": f"Could not parse result as JSON: {str(je)}", 
                        "raw_result": result_text[:500] + "..." if len(result_text) > 500 else result_text
                    }
            else:
                return {"error": "No result returned from function"}
                
        except Exception as e:
            print(f"Error in processing chunk: {e}")
    
    async def retrieve_and_extract_structured_data(self, query="*", filter_condition=None):
        """
        Main method to retrieve data using Knowledge Agent and extract structured output
        """
        try:
            # Create the knowledge agent
            self._create_knowledge_agent()
            
            # Retrieve content using Knowledge Agent
            retrieval_result = self.agent_client.retrieve(
                retrieval_request=KnowledgeAgentRetrievalRequest(
                    messages=[KnowledgeAgentMessage(
                        role="user", 
                        content=[KnowledgeAgentMessageTextContent(text=query)]
                    )],
                    target_index_params=[KnowledgeAgentIndexParams(
                        index_name=index_name, 
                        reranker_threshold=1.4,
                        filter_add_on=filter_condition
                    )],
                )
            )
            
            retrieved_content = retrieval_result.response[0].content[0].text
            print(f"Retrieved content length: {len(retrieved_content)} characters")
            print(f"Retrieved content preview: {retrieved_content[:300]}...")
            
            if not retrieved_content or retrieved_content.strip() == "":
                return {"error": "No content retrieved from Knowledge Agent"}
            
            # Extract structured data using Semantic Kernel
            structured_data = await self._extract_structured_data_from_content(retrieved_content)
            
            return structured_data
            
        except Exception as e:
            print(f"Error in retrieve_and_extract_structured_data: {e}")
            return {"error": f"Error in main retrieval process: {str(e)}"}
        
        finally:
            # Always clean up the knowledge agent
            self._delete_knowledge_agent()
    
    def save_to_csv(self, data, filename="combined_product_reviews.csv"):
        """Save the structured data to a CSV file in Azure Blob Storage"""
        try:
            if isinstance(data, dict) and "error" in data:
                print(f"Cannot save to CSV - error in data: {data['error']}")
                return False
            
            if not data or len(data) == 0:
                print("No data to save to CSV")
                return False
            
            # Create CSV content in memory
            import io
            csv_buffer = io.StringIO()
            fieldnames = ['product_name', 'purchase_date', 'customer_review']
            writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
            
            # Write header
            writer.writeheader()
            
            # Write data rows
            for item in data:
                writer.writerow({
                    'product_name': item.get('product_name', ''),
                    'purchase_date': item.get('purchase_date', ''),
                    'customer_review': item.get('customer_review', '')
                })
            
            csv_content = csv_buffer.getvalue()
            csv_buffer.close()
            
            # Upload to Azure Blob Storage if client is available
            if self.blob_service_client:
                try:
                    # Create container if it doesn't exist
                    container_client = self.blob_service_client.get_container_client(blob_container_name)
                    try:
                        container_client.create_container()
                        print(f"Created container: {blob_container_name}")
                    except Exception:
                        # Container likely already exists
                        pass
                    
                    # Upload the CSV content as a blob
                    blob_client = self.blob_service_client.get_blob_client(
                        container=blob_container_name, 
                        blob=filename
                    )
                    
                    blob_client.upload_blob(
                        csv_content, 
                        overwrite=True,
                        content_type='text/csv'
                    )
                    
                    blob_url = blob_client.url
                    print(f"Successfully saved {len(data)} records to Azure Blob: {blob_url}")
                    return True
                    
                except Exception as blob_error:
                    print(f"Error uploading to blob storage: {blob_error}")
                    print("Falling back to local file save...")
                    # Fall back to local save
                    return self._save_to_local_csv(data, filename, csv_content)
            else:
                print("No blob client available, saving locally...")
                return self._save_to_local_csv(data, filename, csv_content)
            
        except Exception as e:
            print(f"Error in save_to_csv: {e}")
            return False
    
    def _save_to_local_csv(self, data, filename, csv_content=None):
        """Fallback method to save CSV locally"""
        try:
            # Create results directory
            results_dir = os.path.join(self.script_dir, "Ergebnisse")
            os.makedirs(results_dir, exist_ok=True)
            filepath = os.path.join(results_dir, filename)
            
            if csv_content:
                # Use pre-generated CSV content
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(csv_content)
            else:
                # Generate CSV content
                with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
                    fieldnames = ['product_name', 'purchase_date', 'customer_review']
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    
                    writer.writeheader()
                    for item in data:
                        writer.writerow({
                            'product_name': item.get('product_name', ''),
                            'purchase_date': item.get('purchase_date', ''),
                            'customer_review': item.get('customer_review', '')
                        })
            
            print(f"Successfully saved {len(data)} records to local file: {filepath}")
            return True
            
        except Exception as e:
            print(f"Error saving to local CSV: {e}")
            return False
    
    def save_to_json(self, data, filename="combined_product_reviews.json"):
        """Save the structured data to a JSON file in Azure Blob Storage"""
        try:
            if isinstance(data, dict) and "error" in data:
                print(f"Cannot save to JSON - error in data: {data['error']}")
                return False
            
            if not data or len(data) == 0:
                print("No data to save to JSON")
                return False
            
            # Create JSON content
            json_content = json.dumps(data, indent=2, ensure_ascii=False)
            
            # Upload to Azure Blob Storage if client is available
            if self.blob_service_client:
                try:
                    # Create container if it doesn't exist
                    container_client = self.blob_service_client.get_container_client(blob_container_name)
                    try:
                        container_client.create_container()
                    except Exception:
                        # Container likely already exists
                        pass
                    
                    # Upload the JSON content as a blob
                    blob_client = self.blob_service_client.get_blob_client(
                        container=blob_container_name, 
                        blob=filename
                    )
                    
                    blob_client.upload_blob(
                        json_content, 
                        overwrite=True,
                        content_type='application/json'
                    )
                    
                    blob_url = blob_client.url
                    print(f"Successfully saved {len(data)} records to Azure Blob JSON: {blob_url}")
                    return True
                    
                except Exception as blob_error:
                    print(f"Error uploading JSON to blob storage: {blob_error}")
                    print("Falling back to local JSON save...")
                    # Fall back to local save
                    return self._save_to_local_json(data, filename, json_content)
            else:
                print("No blob client available, saving JSON locally...")
                return self._save_to_local_json(data, filename, json_content)
            
        except Exception as e:
            print(f"Error in save_to_json: {e}")
            return False
    
    def _save_to_local_json(self, data, filename, json_content=None):
        """Fallback method to save JSON locally"""
        try:
            # Create results directory
            results_dir = os.path.join(self.script_dir, "Ergebnisse")
            os.makedirs(results_dir, exist_ok=True)
            filepath = os.path.join(results_dir, filename)
            
            if json_content:
                # Use pre-generated JSON content
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(json_content)
            else:
                # Generate JSON content
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"Successfully saved {len(data)} records to local JSON file: {filepath}")
            return True
            
        except Exception as e:
            print(f"Error saving to local JSON: {e}")
            return False

# Main execution function
async def main():
    """Main function to run the combined agentic structured retrieval"""
    try:
        print("Starting Combined Agentic Structured Retrieval for Product Reviews...")
        
        # Create the retrieval instance
        retrieval_system = AgenticStructuredRetrieval()
        
        # Query for all product review data
        query = "Extract all product reviews with product names, purchase dates, and customer reviews"
        
        print(f"Executing query: {query}")
        result = await retrieval_system.retrieve_and_extract_structured_data(query)
        
        # Handle the result
        if isinstance(result, dict) and "error" in result:
            print("Error occurred:")
            print(json.dumps(result, indent=2))
            return
        elif isinstance(result, list):
            print(f"Successfully extracted {len(result)} product reviews")
            
            # Display first few results
            print("\nFirst few results:")
            for i, item in enumerate(result[:3]):
                print(f"{i+1}. Product: {item.get('product_name', 'N/A')}")
                print(f"   Date: {item.get('purchase_date', 'N/A')}")
                print(f"   Review: {item.get('customer_review', 'N/A')[:100]}...")
                print()
            
            # Save to CSV
            if retrieval_system.save_to_csv(result):
                print("✓ Data successfully exported to combined_product_reviews.csv")
            else:
                print("✗ Failed to export to CSV")
                
            # Also save as JSON
            if retrieval_system.save_to_json(result):
                print("✓ Data also saved as JSON")
            else:
                print("✗ Failed to save JSON")
                
        else:
            print("Unexpected result format:")
            print("Result:", result)
            
    except Exception as e:
        print(f"Fatal error in main: {e}")
        print("\nDebug: Check your Azure services are properly configured")

# Run the combined system
if __name__ == "__main__":
    try:
        print("Starting script execution...")
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
