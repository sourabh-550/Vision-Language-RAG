import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  Outlet,
  Link,
  createRootRouteWithContext,
  useRouter,
  HeadContent,
  Scripts,
  type ErrorComponentProps,
} from "@tanstack/react-router";
import type { ReactNode } from "react";

// Archivo, self-hosted, with its width axis so headings can be slightly expanded.
import fontCss from "@fontsource-variable/archivo/wdth.css?url";
import appCss from "../styles.css?url";

const DESCRIPTION = "Ask questions about a PDF and check each answer on the page it came from.";

function NotFoundComponent() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-panel px-4">
      <div className="max-w-md text-center">
        <h1 className="heading text-7xl text-ink">404</h1>
        <h2 className="heading mt-4 text-xl text-ink">Page not found</h2>
        <p className="mt-2 text-sm text-graphite">
          The page you're looking for doesn't exist or has been moved.
        </p>
        <div className="mt-6">
          <Link
            to="/"
            className="inline-flex items-center justify-center rounded-control bg-ink px-4 py-2 text-sm font-semibold text-paper hover:bg-graphite"
          >
            Go home
          </Link>
        </div>
      </div>
    </div>
  );
}

function ErrorComponent({ error, reset }: ErrorComponentProps) {
  console.error(error);
  const router = useRouter();

  return (
    <div className="flex min-h-screen items-center justify-center bg-panel px-4">
      <div className="max-w-md text-center">
        <h1 className="heading text-xl text-ink">This page didn't load</h1>
        <p className="mt-2 text-sm text-graphite">
          Something went wrong on our end. You can try refreshing or head back home.
        </p>
        <div className="mt-6 flex flex-wrap justify-center gap-2">
          <button
            onClick={() => {
              router.invalidate();
              reset();
            }}
            className="inline-flex items-center justify-center rounded-control bg-ink px-4 py-2 text-sm font-semibold text-paper hover:bg-graphite"
          >
            Try again
          </button>
          <a
            href="/"
            className="inline-flex items-center justify-center rounded-control border border-ink px-4 py-2 text-sm font-semibold text-ink hover:bg-desk"
          >
            Go home
          </a>
        </div>
      </div>
    </div>
  );
}

export const Route = createRootRouteWithContext<{ queryClient: QueryClient }>()({
  head: () => ({
    // Defaults for every page; each route sets its own title in its head().
    meta: [
      { charSet: "utf-8" },
      { name: "viewport", content: "width=device-width, initial-scale=1" },
      { title: "DocLens" },
      { name: "description", content: DESCRIPTION },
      { property: "og:title", content: "DocLens" },
      { property: "og:description", content: DESCRIPTION },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary" },
    ],
    links: [
      { rel: "stylesheet", href: fontCss },
      { rel: "stylesheet", href: appCss },
      { rel: "icon", href: "/favicon.svg", type: "image/svg+xml" },
    ],
  }),
  shellComponent: RootShell,
  component: RootComponent,
  notFoundComponent: NotFoundComponent,
  errorComponent: ErrorComponent,
});

function RootShell({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <head>
        <HeadContent />
      </head>
      <body>
        {children}
        <Scripts />
      </body>
    </html>
  );
}

function RootComponent() {
  const { queryClient } = Route.useRouteContext();

  return (
    <QueryClientProvider client={queryClient}>
      {/* Required: nested routes render here. Removing <Outlet /> breaks all child routes. */}
      <Outlet />
    </QueryClientProvider>
  );
}
