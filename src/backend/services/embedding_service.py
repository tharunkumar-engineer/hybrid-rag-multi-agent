# src/backend/services/embedding_service.py

import logging
import uuid
from typing import List

import google.generativeai as genai
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating Gemini embeddings and storing/searching them in Pinecone."""

    def __init__(self, gemini_api_key: str, pinecone_config: dict):
        """Initialize Google Gemini and Pinecone."""

        # ---------------------------------------------------------
        # Configure Google Gemini
        # ---------------------------------------------------------
        genai.configure(api_key=gemini_api_key)
        logger.info("Google AI API configured successfully")

        # ---------------------------------------------------------
        # Initialize Pinecone
        # ---------------------------------------------------------
        try:
            self.pc = Pinecone(api_key=pinecone_config["api_key"])

            index_name = pinecone_config["index_name"]
            configured_dimension = int(pinecone_config["dimension"])

            # Create index only if it does not already exist
            if index_name not in self.pc.list_indexes().names():
                self.pc.create_index(
                    name=index_name,
                    dimension=configured_dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=pinecone_config["cloud"],
                        region=pinecone_config["region"],
                    ),
                )

                logger.info(
                    f"Created new Pinecone index: {index_name} "
                    f"with dimension {configured_dimension}"
                )

            self.pinecone_index = self.pc.Index(index_name)

            # IMPORTANT:
            # This must match the existing Pinecone index dimension.
            self.dimension = configured_dimension

            logger.info("Pinecone initialized successfully")

            print("\n=== Embedding Service Initialization ===")
            print("Embedding Model: Google Gemini gemini-embedding-001")
            print(f"Pinecone Index: {index_name}")
            print(f"Configured Dimension: {self.dimension}")
            print("========================================\n")

        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {str(e)}")
            print(f"Error: Failed to initialize Pinecone: {str(e)}")
            raise RuntimeError("Pinecone initialization failed")

    # -------------------------------------------------------------
    # Generate Embeddings
    # -------------------------------------------------------------
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Gemini embedding-001."""

        try:
            embeddings = []

            batch_size = 100

            logger.info(
                f"Generating embeddings for {len(texts)} "
                f"text chunks using Google Gemini"
            )

            print(
                f"Generating embeddings for {len(texts)} text chunks"
            )

            for i in range(0, len(texts), batch_size):

                batch = texts[i:i + batch_size]

                logger.debug(
                    f"Processing batch "
                    f"{i // batch_size + 1}/"
                    f"{(len(texts) + batch_size - 1) // batch_size}"
                )

                batch_embeddings = []

                for text in batch:

                    try:

                        # -------------------------------------------------
                        # Gemini Embedding Model
                        # -------------------------------------------------
                        #
                        # IMPORTANT:
                        # self.dimension comes from Pinecone configuration.
                        #
                        # If Pinecone dimension = 1024:
                        #
                        # output_dimensionality = 1024
                        #
                        result = genai.embed_content(
                            model="models/gemini-embedding-001",
                            content=text,
                            task_type="retrieval_document",
                            output_dimensionality=self.dimension,
                        )

                        embedding = result["embedding"]

                        # -------------------------------------------------
                        # Safety check
                        # -------------------------------------------------
                        if len(embedding) != self.dimension:

                            logger.error(
                                "Embedding dimension mismatch: "
                                f"Gemini returned {len(embedding)}, "
                                f"but Pinecone requires {self.dimension}"
                            )

                            raise ValueError(
                                f"Embedding dimension mismatch: "
                                f"Gemini returned {len(embedding)}, "
                                f"but Pinecone requires {self.dimension}"
                            )

                        batch_embeddings.append(embedding)

                    except Exception as e:

                        logger.error(
                            f"Failed to generate embedding "
                            f"for text chunk: {str(e)}"
                        )

                        # IMPORTANT:
                        # Fallback vector must also match Pinecone dimension.
                        batch_embeddings.append(
                            [0.0] * self.dimension
                        )

                embeddings.extend(batch_embeddings)

            logger.info(
                f"Successfully generated {len(embeddings)} embeddings"
            )

            print(
                f"Successfully generated {len(embeddings)} embeddings"
            )

            return embeddings

        except Exception as e:

            logger.error(
                f"Failed to generate embeddings: {str(e)}"
            )

            print(
                f"Error: Failed to generate embeddings: {str(e)}"
            )

            raise

    # -------------------------------------------------------------
    # Store Text Embeddings
    # -------------------------------------------------------------
    def store_text_embeddings(
        self,
        text_chunks: List[str],
        pdf_uuid: str,
        original_filename: str = None,
    ) -> int:
        """Generate and store text embeddings in Pinecone."""

        try:

            if not text_chunks:

                logger.warning(
                    "No text chunks provided for embedding"
                )

                return 0

            logger.info(
                f"Processing {len(text_chunks)} "
                f"text chunks for storage"
            )

            print("\n=== Pinecone Storage ===")
            print(
                f"Processing {len(text_chunks)} text chunks"
            )

            # ---------------------------------------------------------
            # Generate embeddings
            # ---------------------------------------------------------
            embeddings = self.generate_embeddings(text_chunks)

            if not embeddings:

                logger.warning(
                    "No embeddings were generated"
                )

                return 0

            # ---------------------------------------------------------
            # Verify dimensions before Pinecone upload
            # ---------------------------------------------------------
            for index, embedding in enumerate(embeddings):

                if len(embedding) != self.dimension:

                    raise ValueError(
                        f"Embedding {index} has dimension "
                        f"{len(embedding)}, expected "
                        f"{self.dimension}"
                    )

            # ---------------------------------------------------------
            # Prepare Pinecone vectors
            # ---------------------------------------------------------
            vectors = []

            for chunk, embedding in zip(
                text_chunks,
                embeddings,
            ):

                vector_id = (
                    f"{pdf_uuid}_{uuid.uuid4()}"
                )

                metadata = {
                    "text": chunk,
                    "pdf_uuid": pdf_uuid,
                    "original_filename": (
                        original_filename
                        or pdf_uuid
                    ),
                }

                vectors.append(
                    (
                        vector_id,
                        embedding,
                        metadata,
                    )
                )

            logger.info(
                f"Upserting {len(vectors)} vectors to Pinecone"
            )

            print(
                f"Upserting {len(vectors)} vectors"
            )

            print(
                f"Vector Dimension: "
                f"{len(vectors[0][1]) if vectors else 'N/A'}"
            )

            # ---------------------------------------------------------
            # Store vectors in Pinecone
            # ---------------------------------------------------------
            self.pinecone_index.upsert(
                vectors=vectors
            )

            logger.info(
                f"Successfully stored "
                f"{len(vectors)} text embeddings in Pinecone"
            )

            print(
                f"Successfully stored "
                f"{len(vectors)} text embeddings"
            )

            print("=======================\n")

            return len(vectors)

        except Exception as e:

            logger.error(
                f"Failed to store embeddings: {str(e)}"
            )

            print(
                f"Error: Failed to store embeddings "
                f"in Pinecone: {str(e)}"
            )

            return 0

    # -------------------------------------------------------------
    # Search Similar Text
    # -------------------------------------------------------------
    def search_similar_text(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[dict]:
        """Search Pinecone for semantically similar text."""

        try:

            # ---------------------------------------------------------
            # Generate query embedding
            # ---------------------------------------------------------
            #
            # Use retrieval_query for a user question.
            #
            result = genai.embed_content(
                model="models/gemini-embedding-001",
                content=query,
                task_type="retrieval_query",
                output_dimensionality=self.dimension,
            )

            query_embedding = result["embedding"]

            # ---------------------------------------------------------
            # Verify query dimension
            # ---------------------------------------------------------
            if len(query_embedding) != self.dimension:

                raise ValueError(
                    f"Query embedding dimension "
                    f"{len(query_embedding)} does not match "
                    f"Pinecone dimension {self.dimension}"
                )

            # ---------------------------------------------------------
            # Search Pinecone
            # ---------------------------------------------------------
            results = self.pinecone_index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
            )

            # ---------------------------------------------------------
            # Extract results
            # ---------------------------------------------------------
            similar_texts = []

            for match in results["matches"]:

                metadata = match.get("metadata", {})

                similar_texts.append(
                    {
                        "text": metadata.get(
                            "text",
                            "",
                        ),
                        "pdf_uuid": metadata.get(
                            "pdf_uuid",
                            metadata.get(
                                "filename",
                                "unknown",
                            ),
                        ),
                        "original_filename": metadata.get(
                            "original_filename",
                            "unknown",
                        ),
                        "score": match.get(
                            "score",
                            0.0,
                        ),
                    }
                )

            logger.info(
                f"Found {len(similar_texts)} "
                f"similar text chunks for query"
            )

            return similar_texts

        except Exception as e:

            logger.error(
                f"Failed to search similar text: {str(e)}"
            )

            return []