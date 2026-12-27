import { useState } from "react";

import type { Question, Result } from "@/lib/api";
import { useLiveQuestion } from "@/lib/queries";
import { answerText, verdictLook, verdictSentence } from "@/lib/verdict";

import { Button } from "./Button";
import { Clipping } from "./Clipping";
import { Glyph } from "./Glyph";
import { QuoteOnly } from "./QuoteOnly";
import { RankingDisclosure } from "./RankingDisclosure";
import { SearchProgress } from "./SearchProgress";
import { VerdictLine } from "./VerdictLine";

/** Answers are usually a few words, so they are set large; long ones step down. */
const answerSize = (answer: string) =>
  answer.length > 80 ? "text-lg leading-snug" : answer.length > 24 ? "text-2xl" : "text-[44px]";

interface Props {
  question: Question;
  pageCount: number;
  /** The open question: its evidence is the one marked on the page and thumbnails. */
  selected: boolean;
  onSelect: () => void;
  onOpenPage: (page: number) => void;
  onAskAgain: () => void;
}

/** One question. Closed it is a line in the history; open it shows the answer and its proof. */
export function QuestionCard(props: Props) {
  const { question, pageCount, selected, onSelect, onOpenPage, onAskAgain } = props;
  const live = useLiveQuestion(question);
  const { result } = live;

  if (result && !selected) return <ClosedCard live={live} result={result} onSelect={onSelect} />;

  return (
    <article className="arrive rounded-panel bg-paper p-5 shadow-page">
      <h2 className="text-[17px] leading-snug font-medium text-slate">{live.question}</h2>

      {live.status === "failed" && (
        <>
          <p className="mt-2 font-medium text-doubt">{live.error}</p>
          <Button look="outline" className="mt-3" onClick={onAskAgain}>
            Ask again
          </Button>
        </>
      )}
      {live.status !== "failed" && !result && (
        <SearchProgress question={live} pageCount={pageCount} />
      )}
      {result && <Answer docId={live.doc_id} result={result} onOpenPage={onOpenPage} />}
    </article>
  );
}

function ClosedCard(props: { live: Question; result: Result; onSelect: () => void }) {
  const look = verdictLook[props.result.verdict];
  return (
    <article>
      <button
        type="button"
        onClick={props.onSelect}
        className="grid w-full grid-cols-[1fr_auto] items-baseline gap-x-4 rounded-panel px-5 py-3 text-left transition-colors duration-150 hover:bg-pen-tint"
      >
        <span className="col-span-2 truncate text-[15px] text-slate">{props.live.question}</span>
        <span className="heading truncate text-lg">{answerText(props.result)}</span>
        <span className={`flex items-center gap-1.5 text-sm font-semibold ${look.text}`}>
          <Glyph name={look.glyph} />
          {look.short}
        </span>
      </button>
    </article>
  );
}

function Answer(props: { docId: string; result: Result; onOpenPage: (page: number) => void }) {
  const { docId, result, onOpenPage } = props;
  const answer = answerText(result);

  return (
    <div className="mt-1 space-y-3">
      <p
        className={`heading break-words ${answerSize(answer)} ${
          // A doubtful answer is never hidden, only marked like a spelling mistake.
          result.verdict === "doubtful"
            ? "pb-1 underline decoration-doubt decoration-wavy decoration-2 underline-offset-4"
            : ""
        }`}
      >
        {answer}
      </p>
      <VerdictLine verdict={result.verdict} sentence={verdictSentence(result)} />
      {result.note && <p className="text-[15px] text-slate">{result.note}</p>}

      {result.citations.map((citation, index) => {
        const proof = {
          citation,
          // The verdict line of a doubtful answer already gives the first reason.
          reason: result.verdict === "doubtful" && index === 0 ? null : citation.reason,
          onOpen: () => onOpenPage(citation.page),
        };
        return citation.boxes.length > 0 ? (
          <Clipping key={index} docId={docId} {...proof} />
        ) : (
          <QuoteOnly key={index} {...proof} />
        );
      })}

      <div className="relative pt-1">
        <RankingDisclosure result={result} />
        {result.verdict !== "not_found" && <CopyAnswer result={result} />}
      </div>
    </div>
  );
}

/** Copies the answer together with what the check said, so the warning travels with it. */
function CopyAnswer({ result }: { result: Result }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(`${result.answer}\n${verdictSentence(result)}`);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // The browser may refuse; then the button simply does not change to "Copied".
    }
  }

  return (
    <Button look="quiet" className="absolute -top-0.5 right-0 text-sm" onClick={() => void copy()}>
      <Glyph name={copied ? "check" : "copy"} />
      {copied ? "Copied" : "Copy"}
    </Button>
  );
}
