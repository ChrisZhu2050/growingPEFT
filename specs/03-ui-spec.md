
## Tabs

- **Main:** Existing chat, model, voice, and status controls.
- **Train Data:** Placeholder page for future training-data tools.

#### Main  
- Conversation UI

| Area | Function |
|---|---|
| Header | Shows the product name and local voice-chat description. |
| Model controls | Select and load a chat model; stop the loaded model. |
| Voice controls | Select an available voice when more than one is provided. |
| Status | Shows chat, ASR, and TTS loading or error state. |
| Conversation | Displays user and assistant messages with audio playback controls. |
| Text input | Sends text with Enter; Shift+Enter adds a new line. |
| Voice input | Holds **Hold to Speak** to record, then transcribes and sends automatically. |
| Left navigation | Rounded sidebar with icon + text tabs for **Main** and **Train Data**. |

The interface uses a GitHub-style two-column layout: a full-height 220px navigation aligned to the left edge and a centered main workspace, with 6px corner radii.  

- Main Flow

1. Open `http://127.0.0.1:7860`.
2. Wait for or load a chat model.
3. Enter text or record speech.
4. View the assistant reply.
5. Play the synthesized voice response or retry speech if synthesis fails.


### Train Data