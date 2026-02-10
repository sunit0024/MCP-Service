import logging
import re
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any

from mcp_client import (
    Configuration, Server, LLMClient, ChatSession
)

logger = logging.getLogger(__name__)

# Chart instruction block to append to system prompts
CHART_INSTRUCTION = """
6. CHART/VISUALIZATION DATA:
   - When your final response contains numerical data that would benefit from a visual chart (e.g. counts over time, category comparisons, distributions), embed a chart specification in your response.
   - Use this EXACT format on its own line:
     <!--CHART:{"type":"bar","title":"Chart Title","xKey":"name","bars":[{"dataKey":"value","color":"#4F46E5"}],"data":[{"name":"Label","value":10}]}-->
   - Supported chart types: "bar", "pie", "line"
   - For PIE charts use: {"type":"pie","title":"...","dataKey":"value","nameKey":"name","data":[{"name":"...","value":...}]}
   - For LINE charts use: {"type":"line","title":"...","xKey":"name","lines":[{"dataKey":"value","color":"#4F46E5"}],"data":[{"name":"...","value":...}]}
   - For BAR charts use: {"type":"bar","title":"...","xKey":"name","bars":[{"dataKey":"value","color":"#4F46E5"}],"data":[{"name":"...","value":...}]}
   - You may include multiple <!--CHART:...--> blocks if multiple visualizations are useful.
   - ALWAYS provide the natural language summary alongside the chart data; the chart is supplementary.
   - Only include chart data when there are 2 or more data points worth visualizing.
"""


def extract_charts_from_response(response: str) -> tuple:
    """
    Extract chart JSON blocks from LLM response text.
    Returns (clean_text, list_of_chart_dicts).
    """
    charts = []
    chart_pattern = r'<!--CHART:(.*?)-->'

    for match in re.finditer(chart_pattern, response, re.DOTALL):
        try:
            chart_data = json.loads(match.group(1).strip())
            if "type" in chart_data and "data" in chart_data:
                charts.append(chart_data)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse chart JSON: {match.group(1)[:100]}")

    # Remove chart markers from the visible text
    clean_text = re.sub(chart_pattern, '', response, flags=re.DOTALL).strip()
    clean_text = re.sub(r'\n{3,}', '\n\n', clean_text)

    return clean_text, charts


class MCPManager:
    """Manages MCP client lifecycle and sessions"""

    def __init__(self):
        self.servers: List[Server] = []
        self.llm_client: Optional[LLMClient] = None
        self.sessions: Dict[str, Any] = {}
        self.initialized = False

    async def initialize(self):
        """Initialize MCP connections (called once on startup)"""
        if self.initialized:
            return

        try:
            # Load configuration
            config = Configuration()
            server_config = config.load_config('servers_config.json')

            # Initialize servers
            self.servers = [
                Server(name, srv_config)
                for name, srv_config in server_config['mcpServers'].items()
            ]

            # Initialize all servers
            for server in self.servers:
                await server.initialize()
                logger.info(f"✓ Initialized server: {server.name}")

            # Create LLM client
            self.llm_client = LLMClient(
                api_key=config.llm_api_key,
                provider=config.get_llm_provider(),
                model_name=config.get_model_name()
            )

            self.initialized = True
            logger.info("MCP Manager initialized successfully")

        except Exception as e:
            logger.error(f"Initialization failed: {e}", exc_info=True)
            raise

    async def process_message(
            self,
            message: str,
            session_id: Optional[str] = None,
            client_code: Optional[str] = "default",
            user_id: str = "default"
    ) -> Dict[str, Any]:
        """Process a chat message"""

        if client_code != "default":
            message = message + " For CLIENT_CODE: " + client_code

        if not self.initialized:
            raise RuntimeError("MCP Manager not initialized")

        # Generate session ID if not provided
        if not session_id:
            session_id = f"session_{uuid.uuid4()}"

        # Get or create session
        if session_id not in self.sessions:
            # NEW: Get all available tools when creating a new session
            all_tools = []
            for server in self.servers:
                tools = await server.list_tools()
                all_tools.extend(tools)

            tools_description = "\n".join([tool.format_for_llm() for tool in all_tools])

            # NEW: Create system message with tools + chart instruction
            system_message = f"""You are an AI agent with access to tools that help you complete user requests. You can call multiple tools in sequence to achieve complex goals.

    AVAILABLE TOOLS:
    {tools_description}

    CRITICAL INSTRUCTIONS FOR MULTI-STEP WORKFLOWS:

    1. SEQUENTIAL TOOL EXECUTION:
       - You can make MULTIPLE tool calls to complete a single user request
       - After each tool execution, you'll receive the result
       - Analyze the result and decide: do you need another tool call, or can you answer the user?
       - Continue calling tools until you have all information needed to answer the user

    2. TOOL CALL FORMAT (when you need to call a tool):
       - Respond with ONLY a JSON object:
       {{
           "tool": "tool-name",
           "arguments": {{
               "argument-name": "value"
           }}
       }}
       - NO markdown code blocks (no ```)
       - NO explanatory text before or after the JSON

    3. FINAL RESPONSE FORMAT (when you're done with tools):
       - After gathering all needed information via tools
       - Provide a clear, natural language response
       - Summarize findings from all tool calls
       - Answer the user's original question comprehensively

    4. PLANNING COMPLEX TASKS:
       - Break down complex requests into sequential tool calls

    5. If no tool is needed for a query, respond directly in natural language. Donot display the client code in the final response. If the user is restricted don't Show Client code only MESSAGE.
    {CHART_INSTRUCTION}
    Remember: You are an autonomous agent. Make decisions about which tools to call and when to stop."""

            self.sessions[session_id] = {
                "history": [
                    {
                        "role": "system",
                        "content": system_message,
                        "timestamp": datetime.now().isoformat()
                    }
                ],  # NEW: Initialize with system message
                "created_at": datetime.now(),
                "user_id": user_id
            }

        session = self.sessions[session_id]

        try:
            # Add user message to history
            session["history"].append({
                "role": "user",
                "content": message,
                "timestamp": datetime.now().isoformat()
            })

            # Create chat session
            chat_session = ChatSession(
                self.servers,
                self.llm_client,
                max_retries=3,
                max_tool_calls=20
            )

            # NEW: Prepare messages for LLM (convert to format expected by LLM)
            messages = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in session["history"]
            ]

            # Process with existing servers (no re-initialization)
            response = await chat_session.process_user_request_with_sequential_tools(
                message,
                messages  # Pass the messages with system prompt
            )

            # Extract chart data from the LLM response
            clean_response, charts = extract_charts_from_response(response)

            # Add assistant response to history (store clean version)
            session["history"].append({
                "role": "assistant",
                "content": clean_response,
                "timestamp": datetime.now().isoformat()
            })

            return {
                "success": True,
                "message": clean_response,
                "session_id": session_id,
                "tool_calls_count": 0,
                "tools_used": [],
                "charts": charts  # NEW: include chart data
            }

        except Exception as e:
            logger.error(f"Message processing error: {e}", exc_info=True)
            return {
                "success": False,
                "message": "Failed to process message",
                "session_id": session_id,
                "error": str(e),
                "charts": []
            }

    async def get_session_history(self, session_id: str) -> List[Dict]:
        """Get session history"""
        return self.sessions.get(session_id, {}).get("history", [])

    async def clear_session(self, session_id: str):
        """Clear a session"""
        if session_id in self.sessions:
            del self.sessions[session_id]

    async def health_check(self) -> bool:
        """Check if service is healthy"""
        return self.initialized and len(self.servers) > 0

    async def cleanup(self):
        """Cleanup resources"""
        for server in self.servers:
            try:
                await server.cleanup()
            except Exception as e:
                logger.warning(f"Cleanup warning for {server.name}: {e}")

        self.initialized = False
        logger.info("MCP Manager cleaned up")