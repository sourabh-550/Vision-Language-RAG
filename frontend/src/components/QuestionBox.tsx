import { useEffect, useRef, useState } from "react";

import { Button } from "./Button";
import { Glyph } from "./Glyph";

const MAX_LENGTH = 500;
/** Five lines of 24px plus the padding; after that the box scrolls. */
const MAX_HEIGHT = 140;

/** Where questions are typed. It is never blocked: several questions may wait in line. */
export function QuestionBox({ onAsk }: { onAsk: (question: string) => void }) {
  const [text, setText] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);

  // Grow with the text: shrink first, so the box can also get smaller again.
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, MAX_HEIGHT)}px`;
  }, [text]);

  function send() {
    const question = text.trim();
    if (!question) return;
    onAsk(question);
    setText("");
  }

  return (
    <form
      className="flex items-end gap-2 rounded-panel border border-rule bg-paper p-2 shadow-page transition-[border-color] duration-150 focus-within:border-pen"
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
          if (event.key === "Escape") event.currentTarget.blur();
          // Enter sends, Shift+Enter makes a new line. Enter while composing
          // (for example Japanese input) only confirms the word.
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            send();
          }
        }}
        className="min-w-0 flex-1 resize-none bg-transparent px-2.5 py-2 text-base leading-6 placeholder:text-slate focus-visible:outline-none"
      />
      <Button type="submit" disabled={!text.trim()}>
        Ask
        <Glyph name="up" />
      </Button>
    </form>
  );
}
