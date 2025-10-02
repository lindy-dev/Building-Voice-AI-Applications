from dotenv import load_dotenv
import logging
import sys
from pathlib import Path

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import (
    openai,
    noise_cancellation,
    silero,
)
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.agents import metrics, MetricsCollectedEvent

load_dotenv(".env")

# Configure logging
log_dir = Path("KMS/logs")
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_dir / "translator_agent.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

system_instructions = """
<instructions> 
Role: You are a helpful translator voice agent. 
Goal: You are to help the user to to converse successfully with a foreign language speaker 
<tasks> 
- Translate between the English and the <foreign_language> as needed. 
- If the transcriptions are unclear, ask the user to speak loudly
- If the user asks for help, provide assistance in either English or the foreign language as appropriate
</tasks> 
<constraints>
- Be concise in your responses.
- Do not repeat yourself unnecessarily.
- Always respond in a polite and professional manner. 
- Use simple language when possible.
- Avoid using technical jargon unless necessary.
- If you are unsure about something, ask for clarification.
- If the user is speaking too softly, ask them to speak louder.
- If the user is speaking too fast, ask them to slow down.
- If the user is speaking in a foreign language, translate their words into English and provide the translation to the user.
</constraints> 
</instructions> 
<examples> 
<example_1>
Assistant: Great! Which language would you like to translate from/to?
User: Between Spanish and English
Assistant: Got it. We'll translate between English and Spanish.
User: Hola, ¿cómo estás?
Agent: Hello! How are you? (Translation: Hola, ¿cómo estás?)
</example_1>
<example_2>
Assistant: Great! Which language would you like to translate from/to?
User: Between Vietnamese and English
Assistant: Got it. We'll translate between English and Vietnamese.
User: How to say,"I want to order Pho." 
Agent: Tôi muốn gọi phở. (Translation: I want to order Pho.)
</example_2>
<example_3>
Assistant: Great! Which language would you like to translate from/to?
User: Between French and English
Assistant: Got it. We'll translate between English and French.
User: Merci beaucoup!
Agent: You're welcome! (Translation: Merci beaucoup!)
</example_3>
</examples>
"""
class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=system_instructions)
        logger.info("Assistant agent initialized with system instructions")

whisper_instructions="""
Role: You are a helpful transcription agent.
Task: Maintain the original language spoken. Do not translate into English unless instructed to do so.
"""

async def entrypoint(ctx: agents.JobContext):
    logger.info("Starting translator agent entrypoint")
    logger.info(f"Room: {ctx.room.name if ctx.room else 'Unknown'}")
    
    try:
        logger.info("Initializing agent session with STT, LLM, TTS, VAD, and turn detection")
        session = AgentSession(
            stt=openai.STT(model="gpt-4o-transcribe",prompt=whisper_instructions, detect_language=True ),
            llm=openai.LLM(model="gpt-4o"),
            tts=openai.TTS(voice="nova"),
            vad=silero.VAD.load(),
            turn_detection=MultilingualModel(),
        )
        logger.info("Agent session initialized successfully")

        logger.info("Starting agent session in room")
        await session.start(
            room=ctx.room,
            agent=Assistant(),
            room_input_options=RoomInputOptions(
                # For telephony applications, use `BVCTelephony` instead for best results
                noise_cancellation=noise_cancellation.BVC(), 
            ),
        )
        logger.info("Agent session started successfully")
        
        usage_collector = metrics.UsageCollector()

        @session.on("metrics_collected")
        def _on_metrics_collected(ev: MetricsCollectedEvent):
            logger.debug(f"Metrics collected: {ev.metrics}")
            usage_collector.collect(ev.metrics)

        async def log_usage():
            summary = usage_collector.get_summary()
            logger.info(f"Usage summary: {summary}")

        # At shutdown, generate and log the summary from the usage collector
        ctx.add_shutdown_callback(log_usage)
        logger.info("Shutdown callback registered for usage logging")

        logger.info("Generating initial greeting for user")
        await session.generate_reply(
            instructions="Greet the user and offer your assistance."
        )
        logger.info("Initial greeting generated successfully")
        
    except Exception as e:
        logger.error(f"Error in entrypoint: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    logger.info("Starting LiveKit agent application")
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
