import { useEffect, useRef, useState } from "react";

import { sampleAnswers, sampleRanking } from "@/lib/sample";
import { lookAt } from "@/lib/stage";
import type { Place } from "@/lib/stage";

import { Glyph } from "../Glyph";
import { Highlights } from "../Highlights";
import { SamplePages } from "./SamplePages";

const steps = [
  {
    title: "Pages become pictures",
    text: "Every page is turned into an image. Tables, charts and layout stay exactly as printed, and no text recognition is used.",
  },
  {
    title: "Search ranks the pages",
    text: "Jina Embeddings v4 compares your question with every page. A second, closer look weighs each word of the question. These are the real scores for “How many employees work in South India?”",
  },
  {
    title: "The best three are read",
    text: "A vision model on Groq looks at those three pages, writes the answer and quotes the words it used.",
  },
  {
    title: "The quote is checked",
    text: "DocLens looks for the quote on the page, in one table row and for the right period. Then it marks the place, or tells you the answer is doubtful.",
  },
];

const ranked = sampleRanking.map(({ page }) => page);
const best = Math.max(...sampleRanking.map(({ score }) => score));

/** The five pages, arranged for each step. */
const arrangements: Place[][] = [
  [
    { x: 9, y: 6, scale: 0.25 },
    { x: 37.5, y: 6, scale: 0.25 },
    { x: 66, y: 6, scale: 0.25 },
    { x: 23, y: 47, scale: 0.25 },
    { x: 52, y: 47, scale: 0.25 },
  ],
  // One under the other, in the order of the ranking, next to their scores.
  [1, 2, 3, 4, 5].map((page) => ({ x: 9, y: 5 + ranked.indexOf(page) * 16.4, scale: 0.1 })),
  [1, 2, 3, 4, 5].map((page) => {
    const place = ranked.indexOf(page);
    return place < 3
      ? {
          x: [30, 6, 58][place] ?? 0,
          y: place === 0 ? 14 : 22,
          scale: place === 0 ? 0.42 : 0.36,
          z: place === 0 ? 3 : 2,
        }
      : { x: place === 3 ? 20 : 60, y: 60, scale: 0.2, opacity: 0 };
  }),
  [1, 2, 3, 4, 5].map((page) =>
    page === 3
      ? lookAt({ x: 0.5, y: 0.25, scale: 0.9 }, { x: 50, y: 38 })
      : { x: page * 14, y: 95, scale: 0.25, opacity: 0 },
  ),
];

/** Four steps that scroll past a picture; the picture rearranges itself for each one. */
export function HowItWorks() {
  const [active, setActive] = useState(0);
  const list = useRef<HTMLOListElement>(null);

  // A step is active while it crosses the middle of the window.
  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting)
            setActive(Number((entry.target as HTMLElement).dataset["step"]));
        }
      },
      { rootMargin: "-55% 0px -44% 0px" },
    );
    list.current?.querySelectorAll("[data-step]").forEach((step) => observer.observe(step));
    return () => observer.disconnect();
  }, []);

  return (
    <section id="how" aria-labelledby="how-title" className="mx-auto max-w-7xl px-5 pt-28 lg:px-10">
      <h2 id="how-title" className="heading max-w-[18ch] text-4xl leading-[1.08] sm:text-6xl">
        How it goes from a question to a place on the page
      </h2>
      <div className="mt-10 lg:grid lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] lg:gap-16">
        <div className="sticky top-20 z-10 self-start max-lg:-mx-5 max-lg:bg-canvas max-lg:px-5 max-lg:pb-3 lg:order-2 lg:top-28 lg:mb-[12vh]">
          <div className="@container relative mx-auto aspect-[10/9] max-h-[42vh] overflow-hidden rounded-stage bg-tint lg:max-h-none">
            <SamplePages
              places={arrangements[active] ?? []}
              scanning={active === 2 ? ranked.slice(0, 3) : []}
              on={{
                page: 3,
                children: active === 3 && <Highlights boxes={sampleAnswers[0].boxes} sweep />,
              }}
            />
            <Scores shown={active === 1} />
            {active === 3 && (
              <p className="arrive absolute bottom-[6%] left-[6%] z-10 flex items-center gap-3 rounded-panel bg-paper px-5 py-3 text-lg font-semibold text-pass shadow-float [animation-delay:800ms]">
                <Glyph name="check" className="size-5" />
                Same row, right words
              </p>
            )}
          </div>
        </div>

        <ol ref={list} className="lg:pb-[10vh]">
          {steps.map((step, index) => (
            <li
              key={step.title}
              data-step={index}
              className={`min-h-[46vh] pt-10 transition-opacity duration-500 lg:flex lg:min-h-[62vh] lg:items-center lg:pt-0 ${
                index === active ? "" : "opacity-50"
              }`}
            >
              <div className="flex gap-5">
                <span
                  className={`heading flex size-11 shrink-0 items-center justify-center rounded-full text-xl transition-colors duration-500 ${
                    index === active ? "bg-pen text-paper" : "bg-tint text-slate"
                  }`}
                >
                  {index + 1}
                </span>
                <div>
                  <h3 className="heading text-3xl">{step.title}</h3>
                  <p className="mt-3 max-w-[44ch] text-lg leading-relaxed text-slate">
                    {step.text}
                  </p>
                </div>
              </div>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}

/** The real scores of the five pages, as bars next to the small pages. */
function Scores({ shown }: { shown: boolean }) {
  return (
    <ol
      aria-hidden={!shown}
      className={`absolute inset-0 transition-opacity duration-500 ${shown ? "delay-500" : "opacity-0"}`}
    >
      {sampleRanking.map(({ page, score }, index) => (
        <li
          key={page}
          className="absolute right-[7%] left-[23%] flex items-center gap-[3%]"
          style={{ top: `${5 + index * 18.2}%`, height: "15.6%" }}
        >
          <span className="w-[24%] shrink-0 font-semibold sm:text-lg">Page {page}</span>
          <span className="h-[34%] min-w-0 flex-1">
            <span
              className={`block h-full rounded-control transition-[width] duration-1000 ease-glide ${
                index < 3 ? "bg-pen" : "bg-slate/40"
              }`}
              style={{ width: shown ? `${(score / best) * 100}%` : "0%" }}
            />
          </span>
          <span className="w-[12%] text-right font-semibold sm:text-lg">{score.toFixed(1)}</span>
        </li>
      ))}
    </ol>
  );
}
