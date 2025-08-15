import json
import discord
import asyncio
from agent import ConversationalAgent
import os
from dotenv import load_dotenv
from threading import Thread

load_dotenv()
# Add any specific names or strings that should also trigger a reply.
# The bot will reply if a message contains any of these strings.
# If not mentioned or dmed.
TARGET_STRINGS = [] 

# Add the usernames of specific users who should always get a reply.
# Note: This is the user's name (e.g., 'username'), not their display name or full tag.
TARGET_USERS = [
    # put your friend names here (the name that appears when you try to mention someone)
]


TOKEN = os.getenv("DISCORD_TOKEN")

intents = discord.Intents.default()
intents.messages = True
intents.message_content = True

client = discord.Client(intents=intents)
agent = ConversationalAgent()

@client.event
async def on_ready():
    """
    This event is triggered once the bot has successfully connected to Discord.
    It prints a confirmation message to your console.
    """
    print(f'Successfully logged in as {client.user.name} ({client.user.id})')
    print('The bot is now ready to receive messages.')
    print('------')


# The character limit for the ambient context sent to the AI.
AMBIENT_CONTEXT_CHAR_LIMIT = 3000

# This dictionary stores the conversation history for each user.
CONVERSATION_HISTORIES = {}    
@client.event
async def on_message(message):
    """
    This event is triggered for every message the bot can see.
    It contains the complete logic for when and how the bot should reply.
    """
    # 1. Prevent the bot from replying to itself.
    if message.author == client.user:
        return

    # 2. Check if the message meets your specific trigger conditions.
    is_user_mentioned = client.user.mentioned_in(message)
    is_dm = isinstance(message.channel, discord.DMChannel)
    
    # Use lowercase for case-insensitive matching.
    message_content_lower = message.content.lower()
    author_name_lower = message.author.name.lower()

    contains_target_string = any(target.lower() in message_content_lower for target in TARGET_STRINGS)
    is_target_user = author_name_lower in [user.lower() for user in TARGET_USERS]

    # 3. If any condition is met, invoke the agent to generate a reply.
    if (is_dm and is_target_user) or (not is_dm and (contains_target_string or is_user_mentioned) and is_target_user):
        
        # Acknowledge that the bot was triggered.
        print(f"--- Triggered by a message from {message.author.name} in {'DM' if is_dm else '#' + message.channel.name} ---")
        
        async with message.channel.typing():
            try:
                # --- This is where we integrate our agent's logic ---

                # a. Get the user_id
                user_id = str(message.author.name)
                if is_dm and user_id == TARGET_USERS[0]:
                    # Special case, if you want to act differently in someone dm
                    user_id = "x"

                # Clean the mention out of the message text so the agent doesn't see it.
                message_text = message.content.replace(f'<@!{client.user.id}>', '').replace(f'<@{client.user.id}>', '').strip()

                # b. Retrieve this user's direct conversation history.
                user_history = CONVERSATION_HISTORIES.get(user_id, [])

                # c. Fetch recent channel history for ambient context.
                ambient_context_string = ""
                char_count = 0
                async for old_message in message.channel.history(limit=10):
                    if old_message.id == message.id: continue
                    formatted_message = f"{old_message.author.display_name}: {old_message.content}\n"
                    if char_count + len(formatted_message) > AMBIENT_CONTEXT_CHAR_LIMIT: break
                    ambient_context_string = formatted_message + ambient_context_string
                    char_count += len(formatted_message)
                
                print(user_id)
                print(ambient_context_string)
                print(user_history)
                
                # d. Call the agent with all the context we've gathered.
                final_state = agent(
                    user_id=user_id,
                    new_message=message_text,
                    history=user_history[-20:],
                    ambient_context=ambient_context_string
                )
                
                reply_text = final_state.get("reply", "Fala muito comigo nao.")
                
                # e. Update the long-term memory with the new turn.
                user_history.append({'role': 'user', 'content': message_text})
                user_history.append({'role': 'ai', 'content': reply_text})
                CONVERSATION_HISTORIES[user_id] = user_history

                # f. Send the agent's generated reply.
                await message.reply(reply_text[:2000])
                print(f"Successfully replied to {message.author.name}.")

            except discord.Forbidden:
                print(f"Error: Could not send message to #{message.channel.name}. Missing permissions?")
            except Exception as e:
                print(f"An unexpected error occurred during agent processing: {e}")





client.run(TOKEN)