// The built-in sample report on the home page. The page images are copies of the real pages,
// and the two answers, their quotes, places and scores are what DocLens really returned
// (saved on 27 December 2026). Nothing here is used when you ask questions yourself.
import page1 from "@/assets/sample/page-1.webp";
import page2 from "@/assets/sample/page-2.webp";
import page3 from "@/assets/sample/page-3.webp";
import page4 from "@/assets/sample/page-4.webp";
import page5 from "@/assets/sample/page-5.webp";

import type { Box, Verdict } from "./api";

/** Page 1 is at index 0. */
export const samplePages = [page1, page2, page3, page4, page5];

export interface SampleAnswer {
  tab: string;
  question: string;
  answer: string;
  verdict: Verdict;
  sentence: string;
  page: number;
  boxes: Box[];
  /** The point of the page (shares of its width and height) to look at, and how close. */
  look: { x: number; y: number; scale: number };
  caption: string;
}

export const sampleAnswers: [SampleAnswer, SampleAnswer] = [
  {
    tab: "An answer it confirmed",
    question: "How many employees work in South India?",
    answer: "120",
    verdict: "confirmed",
    sentence: "Checked: the quote is on page 3.",
    page: 3,
    boxes: [
      [0.1608, 0.249, 0.2453, 0.2677],
      [0.6631, 0.249, 0.6963, 0.2677],
    ],
    look: { x: 0.5, y: 0.25, scale: 0.92 },
    caption: "The region and the number are in the same table row, so the answer is marked.",
  },
  {
    tab: "A mistake it caught",
    question: "What was SmartRetail's revenue in FY 2022?",
    answer: "1600",
    verdict: "doubtful",
    sentence: "Doubtful. This quote is not on page 2, so the answer may be made up.",
    page: 2,
    boxes: [],
    look: { x: 0.5, y: 0.34, scale: 0.92 },
    caption: "The chart says 1800. The model misread it, and DocLens warned instead of agreeing.",
  },
];

/** How the search scored the five pages for the first question, best page first. */
export const sampleRanking = [
  { page: 3, score: 7.33 },
  { page: 1, score: 5.33 },
  { page: 5, score: 4.55 },
  { page: 2, score: 4.44 },
  { page: 4, score: 4.19 },
];

export const SAMPLE_QUESTIONS = [
  "What was SmartRetail's revenue in FY 2021?",
  "How many employees work in South India?",
  "What is SmartRetail's market share in Europe?",
];
