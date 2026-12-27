import { useEffect, useState } from "react";

import { prefersStillness, useSeen } from "@/lib/motion";
import { sampleAnswers } from "@/lib/sample";
import { lookAt } from "@/lib/stage";
import type { Place } from "@/lib/stage";

import { Button } from "../Button";
import { Glyph } from "../Glyph";
import { Highlights } from "../Highlights";
import { VerdictLine } from "../VerdictLine";
import { SamplePages } from "./SamplePages";

/** The moments of the replay: the question, the search, the page, and the checked answer. */
const ASK = 0;
const SEARCH = 1;
const OPEN = 2;
const ANSWER = 3;
/** When each moment begins, in milliseconds. */
const STARTS = [0, 1300, 3100, 4100];

/** While searching, the pages lie side by side like sheets on a desk. */
const spread: Place[] = [
  { x: 6, y: 27, scale: 0.25 },
  { x: 21.5, y: 31, scale: 0.25, z: 2 },
  { x: 37, y: 25, scale: 0.25, z: 3 },
  { x: 52.5, y: 31, scale: 0.25, z: 4 },
  { x: 68, y: 27, scale: 0.25, z: 5 },
];

/** Replays two real answers from the sample report: one that was right and one that was not. */
export function Demo() {
  const [stage, seen] = useSeen<HTMLDivElement>();
  const [chosen, setChosen] = useState<0 | 1>(0);
  const [run, setRun] = useState(0);
  const [moment, setMoment] = useState(ASK);
  const answer = sampleAnswers[chosen];

  useEffect(() => {
    if (!seen) return;
    if (prefersStillness()) {
      setMoment(ANSWER);
      return;
    }
    const timers = STARTS.map((start, index) => setTimeout(() => setMoment(index), start));
    return () => timers.forEach(clearTimeout);
  }, [seen, chosen, run]);

  const opened = moment >= OPEN;
  const places = opened
    ? spread.map((place, index) =>
        index + 1 === answer.page
          ? lookAt(answer.look, { x: 50, y: 41 })
          : { ...place, y: place.y + 70, opacity: 0 },
      )
    : spread;

  return (
    <div>
      <div
        ref={stage}
        className="@container relative aspect-[10/9] overflow-hidden rounded-stage bg-tint sm:aspect-[10/8]"
      >
        <SamplePages
          places={places}
          scanning={moment === SEARCH ? [1, 2, 3, 4, 5] : []}
          on={{
            page: answer.page,
            children: moment === ANSWER && <Highlights boxes={answer.boxes} sweep />,
          }}
        />

        <p className="absolute inset-x-[4%] top-[4%] z-10 flex items-center gap-3 rounded-panel bg-paper px-4 py-3 text-base font-medium shadow-float sm:text-lg">
          <span className="min-w-0 flex-1">
            <TypedText key={`${chosen} ${run}`} text={answer.question} play={seen} />
          </span>
          <span className="flex size-8 shrink-0 items-center justify-center rounded-control bg-pen text-paper">
            <Glyph name="up" />
          </span>
        </p>

        {moment === ANSWER && (
          <div className="arrive absolute inset-x-[4%] bottom-[4%] z-10 rounded-panel bg-paper p-4 shadow-float [animation-delay:700ms] sm:right-auto sm:w-[56%] sm:p-5">
            <p
              className={`heading text-4xl sm:text-[56px] ${
                answer.verdict === "doubtful"
                  ? "pb-1 underline decoration-doubt decoration-wavy decoration-2 underline-offset-4"
                  : ""
              }`}
            >
              {answer.answer}
            </p>
            <div className="mt-3">
              <VerdictLine verdict={answer.verdict} sentence={answer.sentence} />
            </div>
          </div>
        )}
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-2">
        {sampleAnswers.map((option, index) => (
          <Button
            key={option.tab}
            look="outline"
            aria-pressed={chosen === index}
            className={chosen === index ? "border-pen bg-pen-tint text-pen-deep" : ""}
            onClick={() => {
              setMoment(ASK);
              setChosen(index as 0 | 1);
              setRun(run + 1);
            }}
          >
            {option.tab}
          </Button>
        ))}
        <Button
          look="quiet"
          className="ml-auto"
          onClick={() => {
            setMoment(ASK);
            setRun(run + 1);
          }}
        >
          <Glyph name="replay" />
          Replay
        </Button>
      </div>
      <p className="mt-3 text-[15px] text-slate">
        {answer.caption} A replay of a real answer about the sample report.
      </p>
    </div>
  );
}

/** Shows the question letter by letter; screen readers get it whole. */
function TypedText({ text, play }: { text: string; play: boolean }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    if (!play) return;
    if (prefersStillness()) {
      setShown(text.length);
      return;
    }
    const timer = setInterval(() => setShown((n) => Math.min(n + 1, text.length)), 24);
    return () => clearInterval(timer);
  }, [text, play]);

  return (
    <>
      <span className="sr-only">{text}</span>
      <span aria-hidden="true">
        {text.slice(0, shown)}
        {/* Keeps the box at its final height from the start. */}
        <span className="opacity-0">{text.slice(shown)}</span>
      </span>
    </>
  );
}
