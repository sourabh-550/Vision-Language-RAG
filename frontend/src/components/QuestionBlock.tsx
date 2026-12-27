import type { Question } from "@/lib/api";
import { useLiveQuestion } from "@/lib/queries";

import { Button } from "./Button";
import { Clipping } from "./Clipping";
import { LiveLine } from "./LiveLine";
import { QuoteOnly } from "./QuoteOnly";
import { RankingDisclosure } from "./RankingDisclosure";
import { VerdictLine } from "./VerdictLine";

/** Answers are usually a few words, so they are set large; long ones step down. */
const LONG_ANSWER = 80;

interface Props {
  question: Question;
  pageCount: number;
  /** True when this answer's citations are the ones marked on the page and thumbnails. */
  selected: boolean;
  onOpenPage: (page: number) => void;
  onAskAgain: () => void;
}

/** A question with its answer, verdict and proof. Not a chat bubble: a block of a report. */
export function QuestionBlock({ question, pageCount, selected, onOpenPage, onAskAgain }: Props) {
  const live = useLiveQuestion(question);
  const result = live.result;
  const answer = result?.verdict === "not_found" ? "Not in the pages searched." : result?.answer;

  return (
    <article
      className={`border-b border-l-2 border-b-rule px-5 py-5 ${
        selected ? "border-l-ink" : "border-l-transparent"
      }`}
    >
      <h2 className="text-[15px] font-semibold">{live.question}</h2>

      {live.status === "failed" && (
        <>
          <p className="mt-2 text-doubt">{live.error}</p>
          <Button look="outline" className="mt-3" onClick={onAskAgain}>
            Ask again
          </Button>
        </>
      )}

      {live.status !== "failed" && !result && <LiveLine question={live} pageCount={pageCount} />}

      {result && answer !== undefined && (
        <>
          <p
            className={`heading mt-2 leading-snug ${
              answer.length > LONG_ANSWER ? "text-[17px]" : "text-[22px]"
            } ${
              // A doubtful answer is never hidden, only marked like a spelling mistake.
              result.verdict === "doubtful"
                ? "underline decoration-doubt decoration-wavy underline-offset-4"
                : ""
            }`}
          >
            {answer}
          </p>
          <VerdictLine result={result} />
          {result.note && <p className="mt-1 text-sm text-graphite">{result.note}</p>}

          {result.citations.map((citation, index) => {
            const proof = {
              citation,
              // The verdict line of a doubtful answer already gives the first reason.
              reason: result.verdict === "doubtful" && index === 0 ? null : citation.reason,
              onOpen: () => onOpenPage(citation.page),
            };
            return citation.boxes.length > 0 ? (
              <Clipping key={index} docId={live.doc_id} {...proof} />
            ) : (
              <QuoteOnly key={index} {...proof} />
            );
          })}

          <RankingDisclosure result={result} />
        </>
      )}
    </article>
  );
}
