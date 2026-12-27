import type { ButtonHTMLAttributes } from "react";

const base =
  "inline-flex items-center justify-center gap-2 rounded-control font-semibold transition-[background-color,box-shadow,translate] duration-150 active:translate-y-px disabled:cursor-default disabled:opacity-45";

const looks = {
  primary: `${base} bg-pen px-4 py-2 text-paper shadow-page hover:bg-pen-deep`,
  outline: `${base} border border-rule bg-paper px-3.5 py-1.5 text-ink hover:border-slate`,
  danger: `${base} bg-doubt px-4 py-1.5 text-paper hover:brightness-90`,
  quiet: `${base} px-2.5 py-1.5 text-slate hover:bg-pen-tint hover:text-pen-deep`,
  text: "rounded-control font-semibold text-pen underline decoration-pen/35 underline-offset-4 hover:decoration-pen",
};

type Props = ButtonHTMLAttributes<HTMLButtonElement> & { look?: keyof typeof looks };

/** The app's kinds of button: filled, outlined, red for deleting, quiet (toolbars) and text. */
export function Button({ look = "primary", className = "", ...rest }: Props) {
  return <button type="button" className={`${looks[look]} ${className}`} {...rest} />;
}
