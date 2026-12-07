from pathlib import Path
from unittest.mock import MagicMock, patch

from xagent.core.tools.core.RAG_tools.utils.migration_utils import (
    _acquire_migration_lock,
    _infer_embedding_config_from_collection,
    _model_tag_to_model_id,
    _release_migration_lock,
    migrate_collection_metadata,
)
from xagent.core.tools.core.RAG_tools.utils.tag_mapping import register_tag_mapping


def test_migration_lock_refuses_a_second_holder_and_can_be_reacquired(
    tmp_path: Path,
) -> None:
    first = _acquire_migration_lock(str(tmp_path), "vectors")
    assert first is not None and first >= 0
    try:
        second = _acquire_migration_lock(str(tmp_path), "vectors")
        try:
            assert second is None
        finally:
            _release_migration_lock(second)
    finally:
        _release_migration_lock(first)

    reopened = _acquire_migration_lock(str(tmp_path), "vectors")
    try:
        assert reopened is not None and reopened >= 0
    finally:
        _release_migration_lock(reopened)


class TestMigrateCollectionMetadata:
    """Test collection metadata migration."""

    def test_migrate_from_version_0_0_0_to_1_0_0_basic(self):
        """Test basic migration from pre-versioned to 1.0.0."""
        legacy_data = {
            "name": "test_collection",
            "documents": 5,
            "document_names": ["doc1.txt", "doc2.txt"],
            "created_at": "2024-01-01T00:00:00",
            "extra_metadata": {"custom": "value"},
        }

        # Mock inference to avoid real DB connection
        with patch(
            "xagent.core.tools.core.RAG_tools.utils.migration_utils._infer_embedding_config_from_collection"
        ) as mock_infer:
            mock_infer.return_value = (None, None)
            result = migrate_collection_metadata(legacy_data)

        assert result["schema_version"] == "1.0.0"
        assert result["name"] == "test_collection"
        assert result["documents"] == 5
        assert result["document_names"] == ["doc1.txt", "doc2.txt"]
        assert result["extra_metadata"] == {"custom": "value"}
        assert result["embedding_model_id"] is None
        assert result["embedding_dimension"] is None

    def test_migrate_already_at_target_version(self):
        """Test migration when already at target version."""
        data = {
            "schema_version": "1.0.0",
            "name": "test_collection",
            "embedding_model_id": "text-embedding-ada-002",
            "embedding_dimension": 1536,
        }

        result = migrate_collection_metadata(data)

        assert result["schema_version"] == "1.0.0"
        assert result["embedding_model_id"] == "text-embedding-ada-002"
        assert result["embedding_dimension"] == 1536

    @patch(
        "xagent.core.tools.core.RAG_tools.utils.migration_utils._infer_embedding_config_from_collection"
    )
    def test_migrate_with_embedding_inference(self, mock_infer):
        """Test migration with embedding config inference."""
        mock_infer.return_value = ("text-embedding-ada-002", 1536)

        legacy_data = {
            "name": "test_collection",
            "documents": 10,
        }

        result = migrate_collection_metadata(legacy_data)

        assert result["embedding_model_id"] == "text-embedding-ada-002"
        assert result["embedding_dimension"] == 1536
        mock_infer.assert_called_once_with("test_collection")

    @patch(
        "xagent.core.tools.core.RAG_tools.utils.migration_utils._infer_embedding_config_from_collection"
    )
    def test_migrate_without_embedding_inference_skips_db(self, mock_infer):
        """Read-safe migration must not scan LanceDB for embedding config."""
        legacy_data = {
            "name": "test_collection",
            "documents": 10,
        }

        result = migrate_collection_metadata(legacy_data, infer_embedding=False)

        mock_infer.assert_not_called()
        assert result["schema_version"] == "1.0.0"
        assert result["embedding_model_id"] is None
        assert result["embedding_dimension"] is None


class TestInferEmbeddingConfigFromCollection:
    """Test embedding config inference."""

    @patch(
        "xagent.core.tools.core.RAG_tools.utils.migration_utils.get_vector_store_raw_connection"
    )
    def test_infer_no_tables_found(self, mock_conn):
        """Test inference when no embedding tables exist."""
        mock_connection = MagicMock(spec=["table_names", "open_table"])
        mock_conn.return_value = mock_connection
        mock_connection.table_names.return_value = []

        result = _infer_embedding_config_from_collection("test_collection")

        assert result == (None, None)

    @patch(
        "xagent.core.tools.core.RAG_tools.utils.migration_utils.get_vector_store_raw_connection"
    )
    def test_infer_single_model(self, mock_conn):
        """Test inference with single embedding model."""
        mock_connection = MagicMock(spec=["table_names", "open_table"])
        mock_conn.return_value = mock_connection
        mock_connection.table_names.return_value = [
            "embeddings_OPENAI_text_embedding_ada_002"
        ]

        mock_table = MagicMock()
        mock_connection.open_table.return_value = mock_table

        # Mock schema with dimension
        mock_field = MagicMock()
        mock_field.name = "vector"
        mock_field.type.list_size = 1536
        mock_table.schema.__iter__.return_value = [mock_field]

        # Mock search result
        mock_result = MagicMock()
        mock_result.empty = False
        mock_result.__len__.return_value = 10
        mock_table.search.return_value.where.return_value.limit.return_value.to_pandas.return_value = mock_result

        result = _infer_embedding_config_from_collection("test_collection")

        assert result == ("text-embedding-ada-002", 1536)

    def test_infer_attributes_the_twice_tagged_table(self, monkeypatch):
        from xagent.core.model.model import EmbeddingModelConfig
        from xagent.core.tools.core.RAG_tools.core.schemas import ChunkEmbeddingData
        from xagent.core.tools.core.RAG_tools.utils import model_resolver
        from xagent.core.tools.core.RAG_tools.vector_storage.vector_manager import (
            write_vectors_to_db,
        )

        model_id = "platform/text-embedding-v4"
        write_vectors_to_db(
            collection="mig_collection",
            embeddings=[
                ChunkEmbeddingData(
                    doc_id="d1",
                    chunk_id="c1",
                    parse_hash="ph",
                    model=model_id,
                    vector=[0.1, 0.2],
                    text="prefixed",
                    chunk_hash="h-c1",
                )
            ],
            create_index=False,
            user_id=1,
        )
        monkeypatch.setattr(
            model_resolver,
            "_list_model_hub_configs",
            lambda: {
                model_id: EmbeddingModelConfig(
                    id=model_id,
                    model_name="text-embedding-v4",
                    model_provider="dashscope",
                    dimension=2,
                )
            },
        )

        assert _infer_embedding_config_from_collection("mig_collection") == (
            model_id,
            2,
        )

    def test_infer_prefers_an_id_over_another_configs_model_name_alias(
        self, monkeypatch
    ):
        from xagent.core.model.model import EmbeddingModelConfig
        from xagent.core.tools.core.RAG_tools.core.schemas import ChunkEmbeddingData
        from xagent.core.tools.core.RAG_tools.utils import model_resolver
        from xagent.core.tools.core.RAG_tools.vector_storage.vector_manager import (
            write_vectors_to_db,
        )

        alias_config = EmbeddingModelConfig(
            id="sf-bge",
            model_name="BAAI/bge-m3",
            model_provider="dashscope",
            dimension=2,
        )
        id_config = EmbeddingModelConfig(
            id="BAAI/bge-m3",
            model_name="bge-m3",
            model_provider="dashscope",
            dimension=2,
        )
        write_vectors_to_db(
            collection="mig_collection",
            embeddings=[
                ChunkEmbeddingData(
                    doc_id="d1",
                    chunk_id="c1",
                    parse_hash="ph",
                    model="BAAI/bge-m3",
                    vector=[0.1, 0.2],
                    text="prefixed",
                    chunk_hash="h-c1",
                )
            ],
            create_index=False,
            user_id=1,
        )
        monkeypatch.setattr(
            model_resolver,
            "_list_model_hub_configs",
            lambda: {"sf-bge": alias_config, "BAAI/bge-m3": id_config},
        )

        assert _infer_embedding_config_from_collection("mig_collection") == (
            "BAAI/bge-m3",
            2,
        )

    @patch(
        "xagent.core.tools.core.RAG_tools.utils.migration_utils.get_vector_store_raw_connection"
    )
    def test_infer_multiple_models_choose_most_used(self, mock_conn):
        """Test inference with multiple models chooses most used."""
        mock_connection = MagicMock(spec=["table_names", "open_table"])
        mock_conn.return_value = mock_connection
        mock_connection.table_names.return_value = [
            "embeddings_OPENAI_text_embedding_ada_002",
            "embeddings_BAAI_bge_large_zh_v1_5",
        ]

        def mock_open_table(table_name):
            mt = MagicMock()
            mt.name = table_name
            mf = MagicMock()
            mf.name = "vector"
            mf.type.list_size = 1536 if "OPENAI" in table_name else 1024
            mt.schema.__iter__.return_value = [mf]

            mr = MagicMock()
            mr.empty = False
            mr.__len__.return_value = 20 if "OPENAI" in table_name else 5
            mt.search.return_value.where.return_value.limit.return_value.to_pandas.return_value = mr
            return mt

        mock_connection.open_table.side_effect = mock_open_table

        with patch(
            "xagent.core.tools.core.RAG_tools.utils.migration_utils.logger"
        ) as mock_logger:
            result = _infer_embedding_config_from_collection("test_collection")

        assert result == ("text-embedding-ada-002", 1536)
        mock_logger.warning.assert_called_once()


class TestHubTagMapping:
    """Test tag collision handling when building hub lookup maps."""

    def test_register_hub_tag_mapping_warns_on_collision(self) -> None:
        mapping = {"OPENAI_text_embedding_3_large": "hub-id-a"}
        mock_logger = MagicMock()

        register_tag_mapping(
            mapping,
            "OPENAI_text_embedding_3_large",
            "hub-id-b",
            get_identity=lambda item: item,
            logger=mock_logger,
        )

        assert mapping["OPENAI_text_embedding_3_large"] == "hub-id-a"
        mock_logger.warning.assert_called_once_with(
            "Tag collision: %s -> %s vs %s",
            "OPENAI_text_embedding_3_large",
            "hub-id-a",
            "hub-id-b",
        )


class TestModelTagToModelId:
    """Test model tag to model ID conversion."""

    def test_openai_model_conversion(self):
        """Test OpenAI model tag conversion."""
        result = _model_tag_to_model_id("OPENAI_text_embedding_ada_002")
        assert result == "text-embedding-ada-002"

    def test_baai_model_conversion(self):
        """Test BAAI model tag conversion."""
        result = _model_tag_to_model_id("BAAI_bge_large_zh_v1_5")
        assert result == "bge-large-zh-v1-5"
