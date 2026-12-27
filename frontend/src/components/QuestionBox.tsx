import { useEffect, useRef, useState } from "react";

import { Button } from "./Button";

const MAX_LENGTH = 500;
/** Five lines of 22px plus the padding and border; after that the box scrolls. */
const MAX_HEIGHT = 128;

/** Where questions are typed. It is never blocked: several questions may wait in line. */
export function QuestionBox({ onAsk }: { onAsk: (question: string) => void }) {
  const [text, setText] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);

  // Grow with the text: shrink first, so the box can also get smaller again.
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight + 2, MAX_HEIGHT)}px`;
  }, [text]);

  function send() {
    const question = text.trim();
    if (!question) return;
    onAsk(question);
    setText("");
  }

  return (
    <form
      className="flex items-end gap-2 border-t border-rule bg-panel p-3"
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
    >
      <label htmlFor="question" className="sr-only">
        Your question
      </label>
      <textarea
        id="question"
        ref={box}
        rows={1}
        maxLength={MAX_LENGTH}
        value={text}
        placeholder="Ask about this document"
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          // Enter sends, Shift+Enter makes a new line. Enter while composing
          // (for example Japanese input) only confirms the word.
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            send();
          }
        }}
        className="min-w-0 flex-1 resize-none rounded-control border border-graphite bg-paper px-3 py-[6px] leading-[22px] placeholder:text-graphite"
      />
      <Button type="submit">Ask</Button>
    </form>
  );
}
