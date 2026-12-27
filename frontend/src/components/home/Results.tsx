import { useSeen } from "@/lib/motion";

interface Measure {
  title: string;
  hits: number;
  total: number;
  text: string;
}

// Copied from the README and eval/results. Change them only together with those files.
const measures: Measure[] = [
  {
    title: "The right page was among the three it read",
    hits: 33,
    total: 33,
    text: "The same on clean pages and on pages made to look like bad scans. The right page came first for 28 questions on clean pages and 29 on the scan-like ones.",
  },
  {
    title: "The answer was right",
    hits: 14,
    total: 20,
    text: "On 20 newer questions, asked after the first version of the checks was finished. The vision model sometimes misreads a number, or answers when the document does not say. That is why answers are checked.",
  },
  {
    title: "A wrong answer came with a warning",
    hits: 5,
    total: 6,
    text: "None of the 14 right answers was warned about by mistake. Only looking for the quote would have caught 1 of the 6.",
  },
];

/** The project's own test results, one dot per question, misses included. */
export function Results() {
  return (
    <section id="results" aria-labelledby="results-title" className="mt-28 bg-ink text-paper">
      <div className="mx-auto max-w-7xl px-5 py-24 lg:px-10">
        <h2 id="results-title" className="heading max-w-[16ch] text-4xl leading-[1.08] sm:text-6xl">
          Tested, with the misses left in
        </h2>
        <p className="mt-5 max-w-[60ch] text-lg leading-relaxed text-tint">
          Each dot is one question about one of three PDFs. A yellow dot went the way it should.
        </p>

        <div className="mt-14 divide-y divide-paper/20 border-y border-paper/20">
          {measures.map((measure) => (
            <Row key={measure.title} {...measure} />
          ))}
        </div>

        <p className="mt-8 max-w-[78ch] text-[15px] leading-relaxed text-tint">
          The questions were drafted with an AI assistant and checked against the PDFs; a second
          person has not reviewed them yet. The scan-like pages are simulated. The checks have been
          improved since this test, so these are the first version's numbers. “Checked” means the
          quote is on the page. It does not prove that the answer is right.
        </p>
      </div>
    </section>
  );
}

function Row({ title, hits, total, text }: Measure) {
  const [row, seen] = useSeen<HTMLDivElement>();
  return (
    <div
      ref={row}
      className="grid gap-x-12 gap-y-5 py-9 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] lg:items-center"
    >
      <div>
        <h3 className="heading text-2xl">{title}</h3>
        <p className="mt-2 max-w-[52ch] text-[17px] leading-relaxed text-tint">{text}</p>
      </div>
      <div className="flex items-center gap-6">
        <p className="heading w-36 shrink-0 text-4xl whitespace-nowrap max-sm:w-28 max-sm:text-3xl">
          {hits} of {total}
        </p>
        <div aria-hidden="true" className="flex flex-wrap gap-1.5">
          {Array.from({ length: total }, (_, index) => (
            <span
              key={index}
              className={`size-4 rounded-full border-2 transition-colors duration-300 ${
                seen && index < hits ? "border-marker bg-marker" : "border-paper/50"
              }`}
              style={{ transitionDelay: `${index * 35}ms` }}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
