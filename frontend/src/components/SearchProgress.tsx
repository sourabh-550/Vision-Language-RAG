import { useEffect, useState } from "react";

import type { Question } from "@/lib/api";
import { count } from "@/lib/format";

import { Glyph } from "./Glyph";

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

/** Which of the three steps is being worked on. A queued question has not started the first. */
const activeStep: Record<Question["status"], number> = {
  queued: -1,
  searching: 0,
  waiting: 1,
  reading: 1,
  checking: 2,
  done: 3,
  failed: 3,
};

const ring = {
  done: "bg-pen text-paper",
  active: "spin border-[3px] border-pen-tint border-t-pen",
  next: "border-2 border-rule",
};

/** What is happening to a question that has no answer yet, step by step. */
export function SearchProgress({ question, pageCount }: { question: Question; pageCount: number }) {
  const secondsLeft = useCountdown(question.wait_seconds);
  const active = activeStep[question.status];
  const steps = [
    `Search ${count(pageCount, "page")}`,
    "Read the closest pages",
    "Check the quotes",
  ];

  const detail: Partial<Record<Question["status"], string>> = {
    queued: `Waiting for ${count(question.ahead, "earlier question")}`,
    waiting: `The free plan allows about one question a minute. Reading starts in ${secondsLeft} s`,
  };

  return (
    <div role="status" className="mt-3">
      {question.status === "queued" && <p className="mb-2 text-slate">{detail.queued}</p>}
      <ol className="space-y-2.5">
        {steps.map((step, index) => {
          const state = index < active ? "done" : index === active ? "active" : "next";
          return (
            <li key={step} className="flex gap-3">
              <span
                className={`mt-px flex size-5 shrink-0 items-center justify-center rounded-full ${ring[state]}`}
              >
                {state === "done" && <Glyph name="check" className="size-3" />}
              </span>
              <span className={state === "next" ? "text-slate" : "font-semibold"}>
                {step}
                <span className="sr-only">
                  {state === "done" ? ", done" : state === "active" ? ", working on it" : ""}
                </span>
                {state === "active" && question.status === "waiting" && (
                  <span className="block text-sm font-normal text-slate">{detail.waiting}</span>
                )}
              </span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
