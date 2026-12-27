interface Props {
  done: number;
  total: number;
  label: string;
}

/** Fills from the left while pages are being read. */
export function ProgressBar({ done, total, label }: Props) {
  return (
    <span
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={total}
      aria-valuenow={done}
      className="block h-1.5 w-full overflow-hidden rounded-full bg-pen-tint"
    >
      <span
        className="block h-full rounded-full bg-pen transition-[width] duration-500 ease-glide"
        style={{ width: `${total > 0 ? (done / total) * 100 : 0}%` }}
      />
    </span>
  );
}
