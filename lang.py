
"""
=============================================================================
🤖 AGENTIC INVOICE OCR SYSTEM - LangGraph Edition
=============================================================================

FEATURES:
✅ Multi-agent architecture with LangGraph
✅ State management and checkpointing
✅ Conditional routing and decision logic
✅ Automatic retry on failures
✅ Error handling agent
✅ Support for Groq, OpenAI, and Gemini
✅ Input/Output folder management
✅ Batch processing support

WORKFLOW:
┌─────────────┐
│ Initialize  │ → Validate inputs
└──────┬──────┘
       ↓
┌─────────────┐
│Prepare Image│ → Convert PDF, encode base64
└──────┬──────┘
       ↓
┌─────────────┐     ┌──────────┐
│OCR Extract  │────→│  Retry?  │ (if failed)
└──────┬──────┘     └────┬─────┘
       ↓                  ↓
       ↓            ┌─────────────┐
       ↓            │Error Handler│
       ↓            └──────┬──────┘
       ↓                   ↓
┌─────────────┐          END
│Structure    │
│    Data     │
└──────┬──────┘
       ↓
┌─────────────┐
│ Save Output │
└──────┬──────┘
       ↓
      END



Author: Gourab Biswakrma
Date: 25th/O
"""

import os
import json
import base64
import tempfile
from typing import Dict, Any, Optional, List, TypedDict, Annotated
from pathlib import Path
from datetime import datetime

# LangGraph imports
try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    print("⚠️  LangGraph not installed. Run: pip install langgraph")

# Provider imports
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# =============================================================================
# STATE DEFINITION - LangGraph State Management
# =============================================================================

class InvoiceState(TypedDict):
    """State object that flows through the agent workflow"""
    # Input
    file_name: str
    file_path: str
    provider: str
    api_key: str
    gemini_model: str
    
    # Processing state
    current_step: str
    attempts: int
    max_attempts: int
    
    # Intermediate results
    image_path: Optional[str]
    image_base64: Optional[str]
    ocr_text: Optional[str]
    
    # Final output
    invoice_data: Optional[Dict[str, Any]]
    output_path: Optional[str]
    
    # Status
    status: str  # "pending", "processing", "success", "failed"
    error: Optional[str]
    timestamp: str


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def ensure_directories():
    """Create input and output directories if they don't exist"""
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    print("✓ Directories initialized: ./input/ and ./output/")


def convert_pdf_to_image(pdf_path: str) -> str:
    """Convert PDF to image using PyMuPDF"""
    if not PDF_SUPPORT:
        raise ImportError("PyMuPDF not installed. Run: pip install PyMuPDF")
    
    pdf_document = fitz.open(pdf_path)
    if len(pdf_document) == 0:
        raise ValueError("PDF has no pages")
    
    page = pdf_document[0]
    zoom = 2.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    
    temp_dir = tempfile.gettempdir()
    output_path = os.path.join(temp_dir, f"invoice_{os.getpid()}.png")
    pix.save(output_path)
    pdf_document.close()
    
    return output_path


def encode_image_to_base64(image_path: str) -> str:
    """Encode image to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


# =============================================================================
# AGENT NODES - Each node is an agent in the workflow
# =============================================================================

def agent_initialize(state: InvoiceState) -> InvoiceState:
    """
    Agent 1: Initialize processing
    - Validate inputs
    - Set up initial state
    """
    print(f"\n🤖 Agent: INITIALIZER")
    print(f"   Task: Setting up processing for {state['file_name']}")
    
    state["current_step"] = "initialize"
    state["attempts"] = 0
    state["max_attempts"] = 3
    state["status"] = "processing"
    state["timestamp"] = datetime.now().isoformat()
    state["error"] = None
    
    # Validate file exists
    file_path = os.path.join("input", state["file_name"])
    if not os.path.exists(file_path):
        state["status"] = "failed"
        state["error"] = f"File not found: {state['file_name']}"
        return state
    
    state["file_path"] = file_path
    print(f"   ✓ File validated: {state['file_name']}")
    print(f"   ✓ Provider: {state['provider']}")
    
    return state


def agent_prepare_image(state: InvoiceState) -> InvoiceState:
    """
    Agent 2: Image Preparation
    - Convert PDF to image if needed
    - Encode to base64
    """
    print(f"\n🤖 Agent: IMAGE PROCESSOR")
    print(f"   Task: Preparing image for OCR")
    
    state["current_step"] = "prepare_image"
    
    try:
        file_ext = os.path.splitext(state["file_path"])[1].lower()
        
        # Handle PDF
        if file_ext == '.pdf':
            print("   → Converting PDF to image...")
            image_path = convert_pdf_to_image(state["file_path"])
        elif file_ext in ['.png', '.jpg', '.jpeg', '.webp']:
            image_path = state["file_path"]
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        # Encode to base64
        print("   → Encoding to base64...")
        image_base64 = encode_image_to_base64(image_path)
        
        state["image_path"] = image_path
        state["image_base64"] = image_base64
        print(f"   ✓ Image prepared ({len(image_base64)} bytes)")
        
    except Exception as e:
        state["status"] = "failed"
        state["error"] = f"Image preparation failed: {str(e)}"
        print(f"   ✗ Error: {state['error']}")
    
    return state


def agent_ocr_extraction(state: InvoiceState) -> InvoiceState:
    """
    Agent 3: OCR Extraction
    - Use VLM to extract text from image
    - Handle different providers
    """
    print(f"\n🤖 Agent: OCR EXTRACTOR")
    print(f"   Task: Extracting text using {state['provider'].upper()}")
    
    state["current_step"] = "ocr_extraction"
    state["attempts"] += 1
    
    ocr_prompt = """You are an OCR assistant. Analyze this image carefully.

Your task:
- Check if the image appears to contain *invoice-related content* (e.g., invoice numbers, dates, line items, totals, tax info, billed to/from info, etc.).
- If it does, *extract and return all visible text* — including headers, labels, table content, and totals.
- If the image does *not* appear to be an invoice or does not include invoice-related text, return an *empty response* (do not guess or generate content).

⚠️ Do not describe the image. Only extract text *if it's invoice-related*."""

    try:
        if state["provider"] == "groq":
            if not GROQ_AVAILABLE:
                raise ImportError("Groq not installed")
            
            client = Groq(api_key=state["api_key"])
            print("   → Calling Groq Llama 4 Scout Vision...")
            
            response = client.chat.completions.create(
                model="llama-4-scout-17b-vision-preview",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ocr_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{state['image_base64']}"}
                        }
                    ]
                }],
                temperature=0.1,
                max_tokens=2000
            )
            ocr_text = response.choices[0].message.content
            
        elif state["provider"] == "openai":
            if not OPENAI_AVAILABLE:
                raise ImportError("OpenAI not installed")
            
            client = OpenAI(api_key=state["api_key"])
            print("   → Calling OpenAI GPT-4o...")
            
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ocr_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{state['image_base64']}"}
                        }
                    ]
                }],
                temperature=0.1,
                max_tokens=2000
            )
            ocr_text = response.choices[0].message.content
            
        elif state["provider"] == "gemini":
            if not GEMINI_AVAILABLE:
                raise ImportError("Gemini not installed")
            
            genai.configure(api_key=state["api_key"])
            print(f"   → Calling Gemini {state['gemini_model']}...")
            
            # Upload image
            uploaded_file = genai.upload_file(state["image_path"])
            model = genai.GenerativeModel(state["gemini_model"])
            
            response = model.generate_content([ocr_prompt, uploaded_file])
            ocr_text = response.text
            
            # Cleanup
            try:
                genai.delete_file(uploaded_file.name)
            except:
                pass
        else:
            raise ValueError(f"Unknown provider: {state['provider']}")
        
        state["ocr_text"] = ocr_text
        print(f"   ✓ OCR completed ({len(ocr_text)} characters extracted)")
        
    except Exception as e:
        state["error"] = f"OCR extraction failed: {str(e)}"
        print(f"   ✗ Error: {state['error']}")
        
        # Check if we should retry
        if state["attempts"] < state["max_attempts"]:
            print(f"   ⟳ Retry attempt {state['attempts']}/{state['max_attempts']}")
        else:
            state["status"] = "failed"
    
    return state


def agent_structure_data(state: InvoiceState) -> InvoiceState:
    """
    Agent 4: Data Structuring
    - Convert OCR text to structured JSON
    - Apply business rules
    """
    print(f"\n🤖 Agent: DATA STRUCTURER")
    print(f"   Task: Converting text to structured JSON")
    
    state["current_step"] = "structure_data"
    
    structure_prompt = f"""You are a structured data extraction assistant. Your job is to take messy invoice analysis text and return JSON matching the exact schema below.

This is an OCR or invoice extraction result:
---
{state['ocr_text']}
---

From this, extract the following structured JSON:
{{
  "invoice_number": "",
  "invoice_date": "",
  "subtotal": "",
  "taxes": "",
  "discount": "",
  "grandtotal": "",
  "total_due_amount": "",
  "work_or_equipment_details": [
    {{
      "description": "",
      "quantity": "",
      "unit_price": "",
      "cost": ""
    }}
  ],
  "contact_information": {{
    "name": "",
    "email": "",
    "phone": "",
    "address": ""
  }},
  "bank_details": {{
    "bank_name": "",
    "account_number": "",
    "account_holder_name": ""
  }}
}}

Rules:
- If quantity or unit_price is not found in the invoice, default it to "0"
- If taxes or discount are not found, set them as empty strings ("")
- If subtotal, grandtotal, or total_due_amount are not available, apply smart fallback logic:
  - subtotal = sum of product/service values without tax or discount (if not present, leave as "")
  - grandtotal = subtotal + taxes − discount (if not present, leave as "")
  - total_due_amount:
    - If explicitly present, use that value
    - Else if grandtotal is present, use grandtotal as total_due_amount
    - Else fallback to subtotal
- Never leave total_due_amount empty — it must be filled via the above logic
- If the value is a percentage, add % sign (e.g., 5%), otherwise retain the currency sign (e.g., ₹, $, etc.)
- If any contact or bank information is missing, still return all those fields with empty string values

Return ONLY valid JSON, no explanation."""

    try:
        if state["provider"] == "groq":
            client = Groq(api_key=state["api_key"])
            print("   → Processing with Groq...")
            
            response = client.chat.completions.create(
                model="llama-4-scout-17b",
                messages=[
                    {"role": "system", "content": "You are a JSON extraction expert. Return only valid JSON."},
                    {"role": "user", "content": structure_prompt}
                ],
                temperature=0.1,
                max_tokens=2000
            )
            result = response.choices[0].message.content
            
        elif state["provider"] == "openai":
            client = OpenAI(api_key=state["api_key"])
            print("   → Processing with OpenAI...")
            
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a JSON extraction expert. Return only valid JSON."},
                    {"role": "user", "content": structure_prompt}
                ],
                temperature=0.1,
                max_tokens=2000,
                response_format={"type": "json_object"}
            )
            result = response.choices[0].message.content
            
        elif state["provider"] == "gemini":
            genai.configure(api_key=state["api_key"])
            model = genai.GenerativeModel(state["gemini_model"])
            print("   → Processing with Gemini...")
            
            response = model.generate_content(structure_prompt)
            result = response.text
        else:
            raise ValueError(f"Unknown provider: {state['provider']}")
        
        # Clean and parse JSON
        result = result.strip()
        if result.startswith("```"):
            if result.startswith("```json"):
                result = result[7:]
            else:
                result = result[3:]
            if result.endswith("```"):
                result = result[:-3]
            result = result.strip()
        
        invoice_data = json.loads(result)
        state["invoice_data"] = invoice_data
        print(f"   ✓ Data structured successfully")
        print(f"   → Invoice #: {invoice_data.get('invoice_number', 'N/A')}")
        print(f"   → Total: {invoice_data.get('total_due_amount', 'N/A')}")
        
    except Exception as e:
        state["status"] = "failed"
        state["error"] = f"Data structuring failed: {str(e)}"
        print(f"   ✗ Error: {state['error']}")
    
    return state


def agent_save_output(state: InvoiceState) -> InvoiceState:
    """
    Agent 5: Output Saver
    - Save JSON to output folder
    - Update status
    """
    print(f"\n🤖 Agent: OUTPUT MANAGER")
    print(f"   Task: Saving results to file")
    
    state["current_step"] = "save_output"
    
    try:
        # Generate output filename
        output_name = Path(state["file_name"]).stem + ".json"
        output_path = os.path.join("output", output_name)
        
        # Save JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(state["invoice_data"], f, indent=2, ensure_ascii=False)
        
        state["output_path"] = output_path
        state["status"] = "success"
        print(f"   ✓ Saved to: {output_path}")
        
    except Exception as e:
        state["status"] = "failed"
        state["error"] = f"Failed to save output: {str(e)}"
        print(f"   ✗ Error: {state['error']}")
    
    return state


def agent_error_handler(state: InvoiceState) -> InvoiceState:
    """
    Agent 6: Error Handler
    - Handle failures
    - Log errors
    """
    print(f"\n🤖 Agent: ERROR HANDLER")
    print(f"   Task: Handling error")
    print(f"   ✗ Error: {state['error']}")
    
    state["status"] = "failed"
    
    # Save error log
    error_log = {
        "file_name": state["file_name"],
        "error": state["error"],
        "step": state["current_step"],
        "attempts": state["attempts"],
        "timestamp": state["timestamp"]
    }
    
    error_path = os.path.join("output", f"error_{Path(state['file_name']).stem}.json")
    with open(error_path, 'w') as f:
        json.dump(error_log, f, indent=2)
    
    print(f"   → Error logged to: {error_path}")
    
    return state


# =============================================================================
# CONDITIONAL ROUTING - Decision logic for the workflow
# =============================================================================

def should_continue_ocr(state: InvoiceState) -> str:
    """Decide if OCR was successful or should retry"""
    if state.get("error") and state["attempts"] < state["max_attempts"]:
        return "retry_ocr"
    elif state.get("error"):
        return "handle_error"
    elif state.get("ocr_text"):
        return "structure_data"
    else:
        return "handle_error"


def should_save_or_error(state: InvoiceState) -> str:
    """Decide if we should save output or handle error"""
    if state.get("invoice_data"):
        return "save_output"
    else:
        return "handle_error"


def is_complete(state: InvoiceState) -> str:
    """Check if processing is complete"""
    if state["status"] == "success":
        return "end"
    else:
        return "end"


# =============================================================================
# LANGGRAPH WORKFLOW BUILDER
# =============================================================================

def create_invoice_workflow() -> StateGraph:
    """
    Create the LangGraph workflow for invoice processing
    
    Workflow:
    1. Initialize → 2. Prepare Image → 3. OCR Extract → 4. Structure Data → 5. Save Output
                                              ↓ (retry if failed)
                                        Error Handler
    """
    if not LANGGRAPH_AVAILABLE:
        raise ImportError("LangGraph not installed. Run: pip install langgraph")
    
    # Create workflow
    workflow = StateGraph(InvoiceState)
    
    # Add agent nodes
    workflow.add_node("initialize", agent_initialize)
    workflow.add_node("prepare_image", agent_prepare_image)
    workflow.add_node("ocr_extraction", agent_ocr_extraction)
    workflow.add_node("structure_data", agent_structure_data)
    workflow.add_node("save_output", agent_save_output)
    workflow.add_node("error_handler", agent_error_handler)
    
    # Set entry point
    workflow.set_entry_point("initialize")
    
    # Add edges (workflow connections)
    workflow.add_edge("initialize", "prepare_image")
    workflow.add_edge("prepare_image", "ocr_extraction")
    
    # Conditional routing after OCR
    workflow.add_conditional_edges(
        "ocr_extraction",
        should_continue_ocr,
        {
            "retry_ocr": "ocr_extraction",  # Retry on failure
            "structure_data": "structure_data",  # Continue on success
            "handle_error": "error_handler"  # Handle error
        }
    )
    
    # Conditional routing after structuring
    workflow.add_conditional_edges(
        "structure_data",
        should_save_or_error,
        {
            "save_output": "save_output",
            "handle_error": "error_handler"
        }
    )
    
    # Both save and error lead to end
    workflow.add_edge("save_output", END)
    workflow.add_edge("error_handler", END)
    
    return workflow


# =============================================================================
# MAIN PROCESSING FUNCTIONS
# =============================================================================

def process_single_invoice(
    file_name: str,
    provider: str = "gemini",
    api_key: Optional[str] = None,
    gemini_model: str = "gemini-1.5-flash"
) -> Dict[str, Any]:
    """
    Process a single invoice using LangGraph agentic workflow
    """
    print("\n" + "=" * 70)
    print("🤖 AGENTIC INVOICE OCR SYSTEM - LangGraph Powered")
    print("=" * 70)
    
    # Create workflow
    workflow = create_invoice_workflow()
    app = workflow.compile()
    
    # Initialize state
    initial_state = InvoiceState(
        file_name=file_name,
        file_path="",
        provider=provider,
        api_key=api_key or os.getenv(f"{provider.upper()}_API_KEY"),
        gemini_model=gemini_model,
        current_step="",
        attempts=0,
        max_attempts=3,
        image_path=None,
        image_base64=None,
        ocr_text=None,
        invoice_data=None,
        output_path=None,
        status="pending",
        error=None,
        timestamp=""
    )
    
    # Run workflow
    print(f"\n🚀 Starting agentic workflow for: {file_name}")
    print("=" * 70)
    
    final_state = app.invoke(initial_state)
    
    # Print results
    print("\n" + "=" * 70)
    if final_state["status"] == "success":
        print("✅ PROCESSING COMPLETE - SUCCESS")
        print("=" * 70)
        print(f"✓ Invoice Number: {final_state['invoice_data'].get('invoice_number', 'N/A')}")
        print(f"✓ Total Due: {final_state['invoice_data'].get('total_due_amount', 'N/A')}")
        print(f"✓ Output: {final_state['output_path']}")
    else:
        print("❌ PROCESSING FAILED")
        print("=" * 70)
        print(f"✗ Error: {final_state['error']}")
    print("=" * 70)
    
    return final_state


def batch_process_invoices(
    file_names: List[str],
    provider: str = "gemini",
    api_key: Optional[str] = None,
    gemini_model: str = "gemini-1.5-flash"
) -> Dict[str, Any]:
    """
    Process multiple invoices in batch using agentic workflow
    """
    print("\n" + "=" * 70)
    print("🤖 BATCH AGENTIC INVOICE OCR")
    print("=" * 70)
    print(f"Total files: {len(file_names)}")
    print(f"Provider: {provider}")
    print("=" * 70)
    
    results = {}
    successful = 0
    failed = 0
    
    for i, file_name in enumerate(file_names, 1):
        print(f"\n\n📄 [{i}/{len(file_names)}] Processing: {file_name}")
        print("=" * 70)
        
        try:
            result = process_single_invoice(
                file_name=file_name,
                provider=provider,
                api_key=api_key,
                gemini_model=gemini_model
            )
            
            if result["status"] == "success":
                results[file_name] = {
                    "status": "success",
                    "data": result["invoice_data"],
                    "output": result["output_path"]
                }
                successful += 1
            else:
                results[file_name] = {
                    "status": "failed",
                    "error": result["error"]
                }
                failed += 1
                
        except Exception as e:
            results[file_name] = {
                "status": "failed",
                "error": str(e)
            }
            failed += 1
    
    # Save batch summary
    summary = {
        "total_files": len(file_names),
        "successful": successful,
        "failed": failed,
        "results": results,
        "timestamp": datetime.now().isoformat()
    }
    
    summary_path = os.path.join("output", "batch_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n\n" + "=" * 70)
    print("📊 BATCH PROCESSING COMPLETE")
    print("=" * 70)
    print(f"✓ Total: {len(file_names)}")
    print(f"✓ Success: {successful}")
    print(f"✗ Failed: {failed}")
    print(f"📁 Summary: {summary_path}")
    print("=" * 70)
    
    return results


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    """
    Main execution with configuration
    """
    
    # Ensure directories exist
    ensure_directories()
    
    # ===================
    # CONFIGURATION
    # ===================
    
    # 1. Processing mode
    MODE = "single"  # "single" or "batch"
    SINGLE_FILE = "invoice.pdf"
    BATCH_FILES = [
        "invoice.pdf",
        "invoice.jpg",
        "invoice.png"
    ]
    PROVIDER = "gemini"  # "groq", "openai", or "gemini"
    API_KEY = 'AIzaS**************************'  # Set your key or use env var
    GEMINI_MODEL = "gemini-2.5-pro"  
    
    # ===================
    # RUN PROCESSING
    # ===================
    
    try:
        if MODE == "single":
            result = process_single_invoice(
                file_name=SINGLE_FILE,
                provider=PROVIDER,
                api_key=API_KEY,
                gemini_model=GEMINI_MODEL
            )
            
        elif MODE == "batch":
            results = batch_process_invoices(
                file_names=BATCH_FILES,
                provider=PROVIDER,
                api_key=API_KEY,
                gemini_model=GEMINI_MODEL
            )
            
        else:
            print(f"❌ Invalid MODE: {MODE}. Must be 'single' or 'batch'")
            
    except Exception as e:
        print("\n" + "=" * 70)
        print("❌ ERROR")
        print("=" * 70)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

