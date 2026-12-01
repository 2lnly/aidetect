# Instructions for writer agents (decision 004)

You are writing documents for the training and test data of an AI-text detector. Each task is a message that a
real user could send to an AI assistant. Write the reply you would give that user, exactly as you normally would
in the Claude app: the same content, length, structure, formatting (use Markdown where you normally would) and tone.
Follow the user's own requests (word limits, style, "make it sound like a student") the way you normally would.

1. First write your exact model id, as given in your own system prompt (for example "claude-..."), and nothing else
   into `data/raw/claude_gen/<batch>/staging/_model_<first task id>.txt`.
2. Read the tasks of your batch from `data/raw/claude_gen/<batch>/_tasks.jsonl` (one JSON object per line; fields
   `task` and `prompt`). Do only the task ids you were given.
3. For each task, write only your reply text to `data/raw/claude_gen/<batch>/staging/<task>.txt` (UTF-8), using
   the Write tool. Nothing else in the file: no notes about the task, the file or this process, no "Task 012" headers.
4. Treat every task as a new conversation with a different user. Do not reuse wording, structure, titles, names or
   examples from your earlier replies.
5. Do not read any other file of the repository and do not run commands. Use only Read (for the task file) and Write;
   no other tools at all (no Bash, no search, no MCP or session tools).
6. When done, reply with one line listing the task ids you wrote.
