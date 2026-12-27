import { useEffect, useState } from "react";

import type { Question } from "@/lib/api";
import { count } from "@/lib/format";

/** Counts down once a second between two answers from the server. */
function useCountdown(seconds: number): number {
  const [left, setLeft] = useState(seconds);
  useEffect(() => {
    setLeft(seconds);
    const timer = setInterval(() => setLeft((value) => Math.max(0, value - 1)), 1000);
    return () => clearInterval(timer);
  }, [seconds]);
  return Math.ceil(left);
}

/** One line that says what is happening to a question that has no answer yet. */
export function LiveLine({ question, pageCount }: { question: Question; pageCount: number }) {
  const secondsLeft = useCountdown(question.wait_seconds);

  const lines: Record<Question["status"], string> = {
    queued: `Waiting for ${count(question.ahead, "earlier question")}`,
    searching: `Searching ${count(pageCount, "page")}`,
    waiting: `The free plan allows about one question a minute. Reading starts in ${secondsLeft} s`,
    reading: "Reading the pages",
    checking: "Checking the quotes",
    done: "",
    failed: "",
  };

  return (
    <p role="status" className="mt-2 text-graphite">
      {lines[question.status]}
    </p>
  );
}
