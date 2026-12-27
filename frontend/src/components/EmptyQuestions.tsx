import { SAMPLE_FILENAME } from "@/lib/api";

import { Button } from "./Button";

const SAMPLE_QUESTIONS = [
  "What was SmartRetail's revenue in FY 2021?",
  "How many employees work in South India?",
  "What is SmartRetail's market share in Europe?",
];

/** What the question column says before the first question. */
export function EmptyQuestions({
  filename,
  onAsk,
}: {
  filename: string;
  onAsk: (q: string) => void;
}) {
  return (
    <div className="px-5 py-6">
      <h2 className="heading text-xl">Ask about this document</h2>
      <p className="mt-2 text-graphite">
        Specific questions work best: a figure, a name, a date, a row in a table.
      </p>
      {filename === SAMPLE_FILENAME && (
        <ul className="mt-5 space-y-3">
          {SAMPLE_QUESTIONS.map((question) => (
            <li key={question}>
              <Button look="text" className="text-left" onClick={() => onAsk(question)}>
                {question}
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
