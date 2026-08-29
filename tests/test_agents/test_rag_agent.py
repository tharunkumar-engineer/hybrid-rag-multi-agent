# tests/test_agents/test_chatbot_agent.py

import pytest
import os
from unittest.mock import MagicMock, patch, mock_open

# Import the ChatbotAgent and Config directly for testing
from src.backend.agents.rag_agent import ChatbotAgent
from src.backend.config import Config

# The 'mock_chatbot_agent_instance' fixture from conftest.py will mock external dependencies
# and provide a ChatbotAgent instance ready for testing its methods.

def test_chatbot_agent_initialization_success(mocker):
    """Test ChatbotAgent initializes successfully when all dependencies are mocked."""
    
    # Mock all external dependencies
    mocker.patch('src.backend.agents.rag_agent.Pinecone')
    mocker.patch('src.backend.agents.rag_agent.genai.configure')
    mocker.patch('src.backend.agents.rag_agent.genai.GenerativeModel')
    mocker.patch('src.backend.agents.rag_agent.GoogleGenerativeAIEmbeddings')
    mocker.patch('src.backend.agents.rag_agent.PineconeVectorStore')
    mocker.patch('src.backend.config.Config.validate_required_env_vars')

    # Temporarily set dummy environment variables
    os.environ['GEMINI_API_KEY'] = 'dummy_gemini'
    os.environ['PINECONE_API_KEY'] = 'dummy_pinecone'
    os.environ['PINECONE_INDEX'] = 'dummy-index'

    try:
        agent = ChatbotAgent()
        assert agent is not None

    finally:
        os.environ.pop('GEMINI_API_KEY', None)
        os.environ.pop('PINECONE_API_KEY', None)
        os.environ.pop('PINECONE_INDEX', None)
def test_chatbot_agent_initialization_missing_env_vars(mocker):
    """Test ChatbotAgent raises ValueError if required env vars are missing."""
    # Unset critical env vars for this specific test
    if 'GEMINI_API_KEY' in os.environ: del os.environ['GEMINI_API_KEY']
    if 'PINECONE_API_KEY' in os.environ: del os.environ['PINECONE_API_KEY']
    if 'PINECONE_INDEX' in os.environ: del os.environ['PINECONE_INDEX']

    # We need to explicitly re-patch validate_required_env_vars if it's already been loaded.
    # For a clean test, it's better if this test runs before other modules requiring it.
    # Or, you can patch the specific methods within _validate_credentials if it uses them.
    mocker.patch(
    'src.backend.config.Config.validate_required_env_vars',
    side_effect=ValueError("Missing required environment variables")
)

    with pytest.raises(ValueError, match="Pinecone API key"):
        ChatbotAgent()

def test_answer_question_with_context(mock_chatbot_agent_instance, mocker):
    """Test answer_question when relevant context is found."""
    agent = mock_chatbot_agent_instance
    
    # Mock similarity_search_with_score to return dummy documents
    mock_doc1 = MagicMock()
    mock_doc1.page_content = "The event is a tech conference."
    mock_doc2 = MagicMock()
    mock_doc2.page_content = "It will be held in New York."
    agent.vectorstore.similarity_search_with_score.return_value = [
        (mock_doc1, 0.9), (mock_doc2, 0.8)
    ]

    # Mock generate_content call
    mock_response = MagicMock()
    mock_response.text = "The tech conference will be held in New York."
    agent.llm.generate_content.return_value = mock_response

    result = agent.answer_question("Where is the conference?")

    assert result['success'] is True
    assert "tech conference will be held in New York" in result['answer']
    assert result['context_found'] is True
    assert result['num_sources'] == 2
    agent.vectorstore.similarity_search_with_score.assert_called_once_with("Where is the conference?", k=5)
    agent.llm.generate_content.assert_called_once() # We don't check prompt content here, that's integration

def test_answer_question_no_context(mock_chatbot_agent_instance, mocker):
    """Test answer_question when no context is found."""
    agent = mock_chatbot_agent_instance
    agent.vectorstore.similarity_search_with_score.return_value = [] # No results

    mock_response = MagicMock()
    mock_response.text = "I'm sorry, I don't have that specific information."
    agent.llm.generate_content.return_value = mock_response

    result = agent.answer_question("What is the secret ingredient?")

    assert result['success'] is True
    assert "I'm sorry, I don't have that specific information" in result['answer']
    assert result['context_found'] is False
    assert result['num_sources'] == 0
    agent.vectorstore.similarity_search_with_score.assert_called_once()
    agent.llm.generate_content.assert_called_once()

def test_answer_question_agent_error(mock_chatbot_agent_instance, mocker):
    """Test answer_question when an error occurs during processing."""
    agent = mock_chatbot_agent_instance

    agent.vectorstore.similarity_search_with_score.side_effect = Exception(
        "DB connection error"
    )

    result = agent.answer_question("Any question.")

    assert result['success'] is False
    assert "encountered an error" in result['answer']
    assert result['error'] == "DB connection error"
    assert result['context_found'] is False
    assert result['num_sources'] == 0
# Should not proceed to add documents



def test_health_check_all_healthy(mock_chatbot_agent_instance, mocker):
    """Test health_check when all components are healthy."""
    agent = mock_chatbot_agent_instance
    
    # Mock responses for internal health checks
    mock_gemini_response = MagicMock()
    mock_gemini_response.text = "OK"
    agent.llm.generate_content.return_value = mock_gemini_response
    
    agent.index.describe_index_stats.return_value = {} # Any non-error return indicates success
    agent.embeddings.embed_query.return_value = [0.1, 0.2] # Non-empty list
    agent.vectorstore.similarity_search.return_value = [MagicMock()] # Some result

    status = agent.health_check()

    assert status["gemini_api"] is True
    assert status["pinecone_connection"] is True
    assert status["embeddings"] is True
    assert status["vector_store"] is True
    assert status["overall_health"] is True

def test_health_check_gemini_unhealthy(mock_chatbot_agent_instance, mocker):
    """Test health_check when Gemini API fails."""
    agent = mock_chatbot_agent_instance
    agent.llm.generate_content.side_effect = Exception("Gemini down")

    # Ensure other components would pass if called
    agent.index.describe_index_stats.return_value = {}
    agent.embeddings.embed_query.return_value = [0.1, 0.2]
    agent.vectorstore.similarity_search.return_value = [MagicMock()]

    status = agent.health_check()

    assert status["gemini_api"] is False
    assert status["overall_health"] is False # Overall should be false if any component fails

