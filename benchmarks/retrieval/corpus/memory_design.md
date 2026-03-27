# Memory Design

## Structured Memory
Structured memory stores durable user facts such as email, stock code, time range, and preferred language. It is useful for carrying stable facts across turns.

## Task Result Memory
Task result memory preserves completed analysis so later workers can reuse earlier conclusions instead of repeating the same research.

## Retrieval Context
Before generation, the system injects retrieved memories and knowledge evidence into the prompt so the model can answer with grounded context.

## User Profile
User profile memory records stable preferences like zh-CN, table output, markdown format, and concise style.

## Continuation Strategy
When a task is suspended, the next user turn resumes from stored memory and previous task results instead of restarting the workflow from scratch.
