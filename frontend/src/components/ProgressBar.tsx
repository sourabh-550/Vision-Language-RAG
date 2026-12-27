/** A thin ink line that fills from the left while pages are being read. */
export function ProgressBar({
  done,
  total,
  label,
}: {
  done: number;
  total: number;
  label: string;
}) {
  const share = total > 0 ? (done / total) * 100 : 0;
  return (
    <span
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={total}
      aria-valuenow={done}
      className="mt-1 block h-0.5 w-full bg-rule"
    >
      <span className="block h-full bg-ink" style={{ width: `${share}%` }} />
    </span>
  );
}
