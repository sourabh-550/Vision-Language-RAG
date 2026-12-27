import type { ButtonHTMLAttributes } from "react";

const looks = {
  primary:
    "h-9 rounded-control bg-ink px-4 text-sm font-semibold text-paper hover:bg-graphite disabled:bg-graphite",
  outline:
    "h-9 rounded-control border border-ink px-4 text-sm font-semibold text-ink hover:bg-desk disabled:text-graphite",
  text: "rounded-control text-sm text-ink underline underline-offset-4 hover:text-graphite disabled:text-graphite",
};

type Props = ButtonHTMLAttributes<HTMLButtonElement> & { look?: keyof typeof looks };

/** The app's three kinds of button: filled ink, ink outline, and underlined text. */
export function Button({ look = "primary", className = "", ...rest }: Props) {
  return <button type="button" className={`${looks[look]} ${className}`} {...rest} />;
}
