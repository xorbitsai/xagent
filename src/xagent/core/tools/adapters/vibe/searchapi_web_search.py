"""
SearchApi Web Search Tool for xagent
Framework wrapper around the SearchApi Google Search API.
"""

from typing import Any, Dict, List, Mapping, Type

from pydantic import BaseModel, Field

from ...core.searchapi_web_search import SearchApiWebSearchCore
from .base import AbstractBaseTool, ToolCategory, ToolVisibility


class SearchApiWebSearchArgs(BaseModel):
    query: str = Field(description="The search query string")
    num_results: int = Field(
        default=5, description="Number of results to return (max 20)"
    )
    include_content: bool = Field(
        default=False,
        description=(
            "Also include page content for each result. Defaults to false; "
            "prefer fetch_web_content for reading one selected URL."
        ),
    )


class SearchApiWebSearchResult(BaseModel):
    results: List[Dict[str, str]] = Field(
        description="Search results with title, link, snippet, and optional content"
    )


class SearchApiWebSearchTool(AbstractBaseTool):
    """Framework wrapper for the SearchApi web search tool."""

    category = ToolCategory.WEB_TOOLS
    read_only = True  # read-only HTTP search => concurrency-safe

    def __init__(self, api_key: str | None = None) -> None:
        self._visibility = ToolVisibility.PUBLIC
        self._api_key = api_key

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for information using SearchApi's Google Search. "
            "Returns lightweight results with titles, links, and snippets by default. "
            "Set include_content=true only when every result needs page content; "
            "otherwise use fetch_web_content to read one selected URL. "
            "Snippets are often enough for a simple question; fetch at most one "
            "or two pages, and only when they are not. "
            "When reporting how information was found, name web_search for "
            "searching and fetch_web_content for pages fetched with it."
        )

    @property
    def tags(self) -> list[str]:
        return ["search", "web", "information", "research", "searchapi"]

    def args_type(self) -> Type[BaseModel]:
        return SearchApiWebSearchArgs

    def return_type(self) -> Type[BaseModel]:
        return SearchApiWebSearchResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        raise NotImplementedError(
            "SearchApiWebSearchTool only supports async execution."
        )

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        search_args = SearchApiWebSearchArgs.model_validate(args)
        searcher = SearchApiWebSearchCore(api_key=self._api_key)

        results = await searcher.search(
            query=search_args.query,
            max_results=search_args.num_results,
            include_content=search_args.include_content,
        )

        return SearchApiWebSearchResult(results=results).model_dump()
