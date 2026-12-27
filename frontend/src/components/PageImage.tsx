import { useState } from "react";

import { pageImageUrl } from "@/lib/api";

interface Props {
  docId: string;
  page: number;
  alt: string;
  className?: string;
}

/** A small picture of a page. Until the server has rendered it, an empty sheet is shown. */
export function PageImage({ docId, page, alt, className = "" }: Props) {
  const [missing, setMissing] = useState(false);
  const sheet = `block aspect-[1241/1754] rounded-page bg-paper ${className}`;

  if (missing) return <span role="img" aria-label={alt} className={sheet} />;
  return (
    <img
      src={pageImageUrl(docId, page, 240)}
      alt={alt}
      loading="lazy"
      draggable={false}
      className={sheet}
      onError={() => setMissing(true)}
    />
  );
}
