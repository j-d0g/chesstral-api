import os
import chess
from typing import Dict, Any
import asyncio
import logging
import aiohttp

from .base import ChessEngine
from core.types import MoveRequest, MoveResponse

logger = logging.getLogger(__name__)


class DeepSeekEngine(ChessEngine):
    """DeepSeek chess engine implementation"""
    
    def __init__(self, model: str = "deepseek-r1", config: Dict[str, Any] = None):
        super().__init__(f"deepseek-{model}", config)
        self.model = model
        self.api_key = None
        self.available = False
        self.base_url = "https://api.deepseek.com/v1"
        self._last_error_message = ""
    
    async def initialize(self) -> None:
        """Initialize the DeepSeek client"""
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            logger.error("DEEPSEEK_API_KEY environment variable not set")
            return
        
        try:
            # Test the connection
            await self._test_connection()
            self.available = True
            logger.info(f"DeepSeek engine initialized successfully with model {self.model}")
        except Exception as e:
            logger.error(f"Failed to initialize DeepSeek client: {e}")
            self.available = False
    
    async def _test_connection(self) -> None:
        """Test the DeepSeek API connection"""
        try:
            async with aiohttp.ClientSession() as session:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                
                data = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "Test"}],
                    "max_tokens": 1
                }
                
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status == 200:
                        logger.info("DeepSeek API connection test successful")
                    else:
                        raise Exception(f"API test failed with status {response.status}")
        except Exception as e:
            raise Exception(f"DeepSeek API connection test failed: {e}")
    
    async def shutdown(self) -> None:
        """Clean up resources"""
        # No explicit cleanup needed for HTTP client
        pass
    
    async def get_move(self, request: MoveRequest) -> MoveResponse:
        """Get a move from DeepSeek with proper reprompting for invalid moves"""
        if not self.available or not self.api_key:
            raise Exception("DeepSeek engine not available. Check API key and connection.")
            
        try:
            # Create board from FEN
            board = chess.Board(request.fen)
            
            # Use reprompting loop for robust move generation
            move, raw_response, thoughts = await self._reprompt_loop(board, request)
            
            return MoveResponse(
                move=move,
                raw_response=raw_response,
                thoughts=thoughts
            )
            
        except Exception as e:
            logger.error(f"DeepSeek engine error: {e}")
            raise Exception(f"DeepSeek engine error: {str(e)}")
    
    async def _reprompt_loop(self, board: chess.Board, request: MoveRequest, max_retries: int = 5) -> tuple[str, str, str]:
        """Reprompting loop with move validation and specific error feedback"""
        
        for attempt in range(max_retries):
            try:
                # Build prompt for this attempt
                if attempt == 0:
                    prompt = self._build_prompt(board, request.pgn)
                    system_msg = "You are a chess grandmaster. Analyze the position and respond with only the best chess move in standard algebraic notation (e.g., e4, Nf3, O-O, Qxd5). Do not include explanations or commentary."
                else:
                    # For retries, include the error message in the prompt
                    prompt = f"{self._last_error_message}\n\nOriginal position:\n{self._build_prompt(board, request.pgn)}"
                    system_msg = "You made an error in your previous move. Please provide a valid chess move in standard algebraic notation."
                
                logger.info(f"DeepSeek attempt {attempt + 1}/{max_retries}")
                
                # Use shared temperature calculation from base class
                eval_temperature = self.calculate_retry_temperature(request.temperature, attempt, max_retries)
                
                # Prepare request data
                data = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": eval_temperature,  # Use evaluation system's temperature strategy
                    "max_tokens": 50,
                    "stream": False
                }
                
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                
                # Get response from DeepSeek with timeout
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=35)
                    ) as response:
                        if response.status != 200:
                            error_text = await response.text()
                            raise Exception(f"DeepSeek API error {response.status}: {error_text}")
                        
                        result = await response.json()
                        
                raw_response = result["choices"][0]["message"]["content"].strip()
                logger.info(f"DeepSeek raw response: {raw_response}")
                
                # Extract and validate move
                try:
                    move = self._extract_and_validate_move(raw_response, board)
                    # Success!
                    thoughts = f"DeepSeek {self.model} (attempt {attempt + 1}): {raw_response}"
                    return move, raw_response, thoughts
                    
                except ValueError as move_error:
                    # Invalid move - prepare error message for next attempt
                    self._last_error_message = str(move_error)
                    logger.warning(f"Attempt {attempt + 1} failed: {move_error}")
                    
                    if attempt == max_retries - 1:
                        # Last attempt failed
                        raise Exception(f"Failed to get valid move after {max_retries} attempts. Last error: {move_error}")
                    
                    # Continue to next attempt
                    continue
                    
            except asyncio.TimeoutError:
                logger.error(f"Attempt {attempt + 1} timed out")
                if attempt == max_retries - 1:
                    raise Exception("DeepSeek API request timed out after multiple attempts")
                continue
                
        raise Exception(f"Failed to get valid move after {max_retries} attempts")
    
    def _extract_and_validate_move(self, response: str, board: chess.Board) -> str:
        """Extract and validate a move from the response.

        Delegates to the shared base-class implementation; DeepSeek's move
        extraction is identical to the standard SAN/UCI parsing logic.
        """
        return self.extract_and_validate_move(response, board)

    def _extract_move(self, response: str, board: chess.Board) -> str:
        """Legacy method - now calls the new validation method"""
        return self._extract_and_validate_move(response, board)

    def _build_prompt(self, board: chess.Board, pgn_moves: list) -> str:
        """Build the prompt for DeepSeek.

        Delegates to the shared base-class prompt builder; DeepSeek uses the
        standard prompt format.
        """
        return self.build_prompt(board, pgn_moves)