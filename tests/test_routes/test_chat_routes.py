# tests/test_routes/test_chat_routes.py

import json
import os
import tempfile
from unittest.mock import patch, MagicMock
from src.backend import create_app
from fastapi.testclient import TestClient
from fastapi import HTTPException

# Assuming your conftest.py defines 'app_client' fixture

def test_root_endpoint(app_client):
    """Test the root endpoint for basic info."""
    client, _, app = app_client
    response = client.get('/')
    assert response.status_code == 200
    data = response.json()
    assert data['message'] == "PDF Assistant Chatbot API"
    assert "version" in data
    assert "endpoints" in data

def test_health_check_success(app_client):
    """Test the /health endpoint when the orchestrator is healthy."""
    client, _, app = app_client

    mock_orchestrator = MagicMock()
    mock_orchestrator.get_service_health.return_value = {
        "gemini_api": True,
        "pinecone_connection": True,
        "embeddings": True,
        "vector_store": True,
        "overall_health": True
    }

    # Get the FastAPI app from the test fixture
    # and replace the orchestrator used by /health
    client.app.state.orchestrator = mock_orchestrator

    response = client.get('/health')

    assert response.status_code == 200

    data = response.json()

    assert data['status'] == "healthy"
    
    mock_orchestrator.get_service_health.assert_called_once()

def test_health_check_failure(app_client):
    """Test the /health endpoint when the orchestrator is unhealthy."""
    client, _, app = app_client

    mock_orchestrator = MagicMock()
    mock_orchestrator.get_service_health.return_value = {
        "gemini_api": False,
        "pinecone_connection": True,
        "embeddings": True,
        "vector_store": True,
        "overall_health": False
    }

    app.state.orchestrator = mock_orchestrator

    response = client.get('/health')

    assert response.status_code == 200

    data = response.json()

    assert data['status'] == "degraded"
    

    mock_orchestrator.get_service_health.assert_called_once()

def test_health_check_agent_not_initialized(app_client):
    """Test /health when the orchestrator is not initialized."""
    client, _, app = app_client

    # Simulate missing orchestrator
    app.state.orchestrator = None

    response = client.get('/health')

    assert response.status_code == 200

    data = response.json()

    assert data['status'] == "unhealthy"
    assert data['message'] == "Orchestrator not initialized"
    assert data['services']['orchestrator'] is False
    assert data['services']['chatbot_agent'] is False
    assert data['services']['overall_health'] is False

def test_answer_question_success(app_client):
    """Test the /answer endpoint with a valid query."""
    client, mock_chatbot_agent, app = app_client
    mock_chatbot_agent.answer_question.return_value = {
        "answer": "This is a test answer.",
        "success": True,
        "context_found": True,
        "num_sources": 1,
        "error": None
    }
    response = client.post('/answer', json={'query': 'What is the event?'})
    assert response.status_code == 200
    data = response.json()
    assert data['answer'] == "This is a test answer."
    mock_chatbot_agent.answer_question.assert_called_once_with(
    'What is the event?',
    pdf_uuid=None
)

def test_answer_question_empty_query(app_client):
    """Test /answer with an empty query."""
    client, _, app = app_client
    response = client.post('/answer', json={'query': ''})
    assert response.status_code == 400
    data = response.json()
    assert "provide a valid question" in data['detail']['answer']

def test_answer_question_no_json(app_client):
    """Test /answer with no JSON data."""
    client, _, app = app_client

    response = client.post('/answer', data='not json')

    assert response.status_code == 422

def test_answer_question_agent_failure(app_client):
    """Test /answer when the orchestrator encounters an internal error."""
    client, _, app = app_client

    mock_orchestrator = MagicMock()
    mock_orchestrator.process_query.side_effect = Exception(
        "Internal agent error"
    )

    app.state.orchestrator = mock_orchestrator

    response = client.post(
        '/answer',
        json={'query': 'What is the event?'}
    )

    assert response.status_code == 500

    data = response.json()

    assert "error occurred while processing" in data['detail']['answer']
    assert "Orchestrator error: Internal agent error" in data['detail']['error']

    mock_orchestrator.process_query.assert_called_once()
def test_upload_pdf_success(app_client, mocker):
    """Test the /uploadpdf endpoint with a valid PDF file."""
    client, _, app = app_client

    mock_process_pdf_upload = mocker.patch(
        'src.backend.utils.upload_pdf.process_pdf_upload'
    )

    mock_process_pdf_upload.return_value = {
        "success": True,
        "message": "PDF uploaded and processed successfully"
    }
    # Create a dummy PDF file
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
        temp_pdf.write(b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj 2 0 obj<</Type/Pages/Count 0>>endobj\nxref\n0 3\n0000000000 65535 f\n0000000009 00000 n\n0000000074 00000 n\ntrailer<</Size 3/Root 1 0 R>>startxref\n106\n%%EOF")
        temp_pdf_path = temp_pdf.name

    try:
        with open(temp_pdf_path, 'rb') as f:
            response = client.post('/uploadpdf',
            files={
            'file': (
                'test_document.pdf',
                f,
                'application/pdf'
            )
        }
    )

        assert response.status_code == 200
        data = response.json()
        assert data['success'] is True
        assert "uploaded and processed successfully" in data['message']
        mock_process_pdf_upload.assert_called_once()
        # You might add checks for the arguments passed to upload_data here
    finally:
        os.unlink(temp_pdf_path) # Clean up the dummy file

def test_upload_pdf_invalid_file_type(app_client):
    """Test /uploadpdf with an invalid file type (e.g., .txt)."""
    client, _, app = app_client
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temp_txt:
        temp_txt.write(b"This is a text file.")
        temp_txt_path = temp_txt.name

    try:
        with open(temp_txt_path, 'rb') as f:
            response = client.post(
                '/uploadpdf',
                files={'file': ('invalid_document.txt', f, 'text/plain')
    }
)
        assert response.status_code == 400
        data = response.json()
        assert data['detail']['success'] is False
        assert "Only PDF files are allowed" in data['detail']['message']
    finally:
        os.unlink(temp_txt_path)

def test_upload_pdf_no_file(app_client):
    """Test /uploadpdf without providing a file."""
    client, _, app = app_client
    response = client.post('/uploadpdf') # No file in data
    assert response.status_code == 400
    data = response.json()
    assert data['detail']['success'] is False
    assert "No file provided" in data['detail']['message']

def test_upload_pdf_empty_filename(app_client):
    """Test /uploadpdf when an empty filename is submitted."""
    client, _, app = app_client

    response = client.post(
        "/uploadpdf",
        files={
            "file": ("", b"", "application/pdf")
        }
    )

    assert response.status_code == 400
    data = response.json()

    assert data["detail"]["success"] is False
    assert data["detail"]["message"] == "No file provided"
    assert data["detail"]["error"] == "Missing file"

def test_upload_pdf_too_large(mocker, app_client):
    """Test /uploadpdf with a file exceeding the maximum size."""
    client, _, app = app_client

    # Patch MAX_FILE_SIZE for this test to 100 bytes
    mocker.patch(
        'src.backend.utils.upload_pdf.config.MAX_FILE_SIZE',
        100
    )

    # Create a dummy file larger than 100 bytes
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
        temp_pdf.write(b"a" * 200)
        temp_pdf_path = temp_pdf.name

    try:
        with open(temp_pdf_path, 'rb') as f:
            response = client.post(
                '/uploadpdf',
                files={
                    'file': ('large_doc.pdf', f, 'application/pdf')
                }
            )

        assert response.status_code == 413

        data = response.json()
        print("RESPONSE JSON:", data)
    finally:
        os.unlink(temp_pdf_path)
def test_upload_pdf_agent_processing_failure(app_client, mocker):
    """Test /uploadpdf when PDF processing fails."""
    client, _, app = app_client

 # Mock the current PDF processing function used by the route
    mock_process_pdf_upload = mocker.patch(
        "src.backend.utils.upload_pdf.process_pdf_upload",
        side_effect=HTTPException(
            status_code=500,
            detail={
                "success": False,
                "message": "Failed to process the PDF file",
                "error": "Processing failed"
            }
        )
    )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
        temp_pdf.write(b"%PDF-1.4\n")
        temp_pdf_path = temp_pdf.name

    try:
        with open(temp_pdf_path, "rb") as f:
            response = client.post(
                "/uploadpdf",
                files={
                    "file": ("fail_doc.pdf", f, "application/pdf")
                }
            )

        assert response.status_code == 500

        data = response.json()
        print("RESPONSE JSON:", data)
        assert data["detail"]["success"] is False
        assert "Failed to process the PDF file" in data["detail"]["message"]
        mock_process_pdf_upload.assert_called_once()

    finally:
        os.unlink(temp_pdf_path)


