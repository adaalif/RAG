import pytest
from langchain_core.documents import Document
from backend.retriever import reciprocal_rank_fusion, _deduplicate


class TestReciprocalRankFusion:
    def test_basic_fusion(self):
        list_a = [
            Document(page_content="doc one about cats"),
            Document(page_content="doc two about dogs"),
        ]
        list_b = [
            Document(page_content="doc two about dogs"),
            Document(page_content="doc three about birds"),
        ]
        fused = reciprocal_rank_fusion([list_a, list_b])
        # "doc two about dogs" appears in both lists, should rank highest
        assert fused[0].page_content == "doc two about dogs"
        assert len(fused) == 3

    def test_empty_lists(self):
        result = reciprocal_rank_fusion([[], []])
        assert result == []

    def test_single_list(self):
        docs = [Document(page_content="only one")]
        result = reciprocal_rank_fusion([docs])
        assert len(result) == 1

    def test_deduplication(self):
        """Documents with identical content should be deduped."""
        list_a = [Document(page_content="same content here")]
        list_b = [Document(page_content="same content here")]
        result = reciprocal_rank_fusion([list_a, list_b])
        assert len(result) == 1
