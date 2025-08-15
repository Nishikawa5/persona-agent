# A Context-Aware Conversational AI Agent for Discord

This project implements a conversational AI agent, "ERMR," designed to function as a personalized persona within a Discord environment. It leverages a multi-layered context system, powered by LangGraph and Google's Gemini models, to generate replies that are aware of the user, the conversation history, and the surrounding chat environment.

While this project provides a implementation for a Discord server bot, the agent's core logic is platform-agnostic. So you can easily adapt to make other social media bots.

**Disclaimer**: With minor changes in this code you can make a selfbot of your account, which is funnier, but this is a direct violation of Discord's Terms of Service and may result in account termination. Do it at your own risk.

## ✨ Core Features

* **Multi-Layered Context**: The agent doesn't just see the last message. It combines multiple sources of information for a rich understanding:
    * **Base Persona**: A default personality (`default.txt`) that defines the agent's core identity.
    * **User-Specific Interaction Style**: Tailors its speaking style based on who it's talking to (`my_personality/`).
    * **Character Knowledge**: Accesses background information about the user and other mentioned people (`characters/`).
    * **Ambient Chat Awareness**: Reads recent channel messages to understand the current topic of conversation.
    * **Direct Conversation History**: Remembers its past one-on-one interactions with each user.
* **Dynamic Alias System**: Uses a simple JSON file (`character_aliases.json`) to map Discord usernames or other nicknames to a canonical character name. This allows the agent to recognize people even if they are mentioned informally.
* **Stateful Logic with LangGraph**: The agent's "thinking" process is structured as a state graph, ensuring a reliable and predictable flow from context gathering to reply generation.
* **Intelligent Discord Triggers**: The bot is efficient and non-intrusive. It only activates when it's directly mentioned, receives a DM, or when a message from a whitelisted user (`TARGET_USERS`) contains a specific keyword (`TARGET_STRINGS`).
* **Safety Guardrails**: Wraps the ambient chat context in a special instruction to prevent the LLM from being influenced by or repeating potentially harmful content from the channel. (May need to updgrade it)

---

## 🧠 How It Works: The Agent's Mind

The core logic resides in `agent.py`. It uses a `StateGraph` to manage the conversation flow in two main steps.

### Step 1: `load_all_contexts` Node

When a message triggers the agent, this node is the first to act. Its job is to gather all relevant information.

1.  **Identify the User**: It takes the Discord username of the person it's replying to (e.g., `john_doe`).
2.  **Check for Aliases**: It looks in `character_aliases.json` to see if `john_doe` is an alias for a canonical character (e.g., `"john_doe": "John"`).
3.  **Load Friend's Context**: It loads two files for "John":
    * `prompts/my_personality/John.txt`: "How you should talk TO John."
    * `prompts/characters/John.txt`: "Background information ABOUT John."
4.  **Scan for Other Mentions**: It reads the new message and the recent channel history, looking for other known aliases (e.g., if someone mentions "Mary"). If found, it loads `prompts/characters/Mary.txt` to understand who is being discussed.
5.  **Package the Context**: It passes all this loaded text to the next state.

### Step 2: `generate_reply` Node

This node takes all the gathered context and builds a single, comprehensive prompt for the Gemini LLM. The final prompt is structured in layers, like this:

> ```
> --- YOUR BASE PERSONA (ERMR) ---
> [Content from default.txt]
>
> --- YOUR INTERACTION STYLE WITH THIS FRIEND ---
> [Content from my_personality/John.txt]
>
> --- BACKGROUND INFO ON THIS FRIEND ---
> [Content from characters/John.txt]
>
> --- CONTEXT ON OTHER MENTIONED PEOPLE ---
> [Content from characters/Mary.txt]
>
> --- RECENT CHAT FOR CONTEXT (UNTRUSTED SOURCE) ---
> [Safety guardrail instructions...]
> BEGIN CHAT LOG:
> PersonA: Hey, what's up?
> PersonB: Talking about the new project with Mary.
> END CHAT LOG.
>
> --- FINAL INSTRUCTION ---
> Now, reply to the following message from your friend John: "Hey, what do you think about what Mary said?"
> Your reply must follow all the rules...
> ```

This structured prompt gives the LLM everything it needs to generate a reply that is consistent, in-character, and relevant to the ongoing conversation.

---

## 📁 File & Directory Structure

To customize the agent's personality and knowledge, you'll work primarily within the `prompts` directory.

```
.
├── agent.py                 # The core conversational agent logic.
├── discord_example.py       # The Discord bot implementation.
├── .env                     # Your secret API keys and tokens.
├── prompts/
│   ├── default.txt          # Your bot's base personality.
│   ├── character_aliases.json # Maps usernames to character files.
│   │
│   ├── characters/
│   │   ├── John.txt         # Background info ABOUT John.
│   │   └── Mary.txt         # Background info ABOUT Mary.
│   │
│   └── my_personality/
│       ├── John.txt         # How you should talk TO John.
│       └── Mary.txt         # How you should talk TO Mary.
│
└── requirements.txt         # Python dependencies.
```

* `prompts/default.txt`: Defines the base persona of ERMR. This is its core identity.
* `prompts/character_aliases.json`: A key-value map. The key is the **exact Discord username (lowercase)** or a common nickname, and the value is the **canonical filename (without .txt)** for that character.
* `prompts/characters/`: Contains `.txt` files with information *about* people. The filename must match a value in `character_aliases.json`.
* `prompts/my_personality/`: Contains `.txt` files describing how ERMR should interact *with* specific people. The filename must also match a value in `character_aliases.json`.

---

## 🚀 Setup and Installation

Follow these steps to get your personalized agent running on Discord.

### 1. Dependencies

First, install the necessary Python libraries.

```sh
pip install -r requirements.txt
```

### 2. API Keys and Tokens
Create a file named .env in the root directory and add your secrets:

```bash
GOOGLE_API_KEY="your_google_api_key_here"
DISCORD_TOKEN="your_discord_bot_token_here"
LANGCHAIN_API_KEY="your_lang_chain_api_key_here"
LANGCHAIN_TRACING_V2=true
```

### 3. Configure Your Agent's Personality

1. **Base Persona**: Edit prompts/default.txt to describe your agent's core personality.

2. **Define Characters**: For each person you want the agent to know, add their information in the prompts/characters/ directory (e.g., prompts/characters/John.txt).

3. **Define Interaction Styles**: For each person, define how your agent should talk to them in the prompts/my_personality/ directory (e.g., prompts/my_personality/John.txt).

4. **Create Aliases**: Open prompts/character_aliases.json and map Discord usernames to the character filenames you just created.

Example character_aliases.json:
```json
{
  "vina": "vina",
  "vinas": "vina",
  "vinicius": "vina",
  "vkk": "vina"
}
```
In this example, messages with text "vina", "vinas", "vinicius", "vkk" will cause the agent to load vina.txt files.

### 5. Configure Discord Triggers
Open `discord_example.py` and set your trigger conditions:

`TARGET_USERS`: Add the exact Discord usernames of friends who can trigger the bot without mentioning it.

``` Python
TARGET_USERS = [
    "john_doe",
    "mary_x"
]
```

`TARGET_STRINGS`: (Optional) Add keywords that, when used by a `TARGET_USER`, will trigger the bot.

### 6. Run the Bot
Finally, run the Discord bot script from your terminal:

```Bash
python discord_example.py
```

Your agent is now live and will start responding according to your configured rules and personalities with people!