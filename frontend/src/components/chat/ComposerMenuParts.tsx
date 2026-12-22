import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  type ComponentPropsWithoutRef,
  type ReactNode,
} from "react";
import { File } from "lucide-react";

import { LoadingWords } from "@/components/ui/loading";
import { splitName } from "@/components/ui/middle-truncate";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { findQueryMatches, resourceDisplayName } from "@/features/resources/presentation";
import { formatBytes } from "@/lib/format";
import type { ResourceRecord } from "@/types";

/* What the lists above the composer share: the scrolling list, one file, and the wait. */

const markMoreBelow = (list: HTMLDivElement): void => {
  const more = list.scrollTop + list.clientHeight < list.scrollHeight - 1;
  list.toggleAttribute("data-more-below", more);
};

/** A listbox that fades at its lower edge while there is more to scroll to. */
export const ComposerMenuList = forwardRef<
  HTMLDivElement,
  ComponentPropsWithoutRef<"div"> & {
    /** How many rows it holds. */
    count: number;
  }
>(function ComposerMenuList({ count, ...props }, ref) {
  const listRef = useRef<HTMLDivElement | null>(null);
  useImperativeHandle(ref, () => listRef.current as HTMLDivElement, []);

  useEffect(() => {
    if (listRef.current) {
      markMoreBelow(listRef.current);
    }
  }, [count]);

  // The popover learns how much room it has only after it is placed.
  useEffect(() => {
    const list = listRef.current;
    if (!list || typeof ResizeObserver === "undefined") {
      return;
    }
    const observer = new ResizeObserver(() => markMoreBelow(list));
    observer.observe(list);
    return () => observer.disconnect();
  }, []);

  return (
    <div
      ref={listRef}
      role="listbox"
      className="composer-menu-list"
      onScroll={(event) => markMoreBelow(event.currentTarget)}
      {...props}
    />
  );
});

const emphasize = (text: string, offset: number, ranges: ReturnType<typeof findQueryMatches>): ReactNode => {
  const parts: ReactNode[] = [];
  let cursor = 0;
  for (const range of ranges) {
    const start = Math.max(range.start - offset, cursor);
    const end = Math.min(range.end - offset, text.length);
    if (end <= start) {
      continue;
    }
    if (start > cursor) {
      parts.push(text.slice(cursor, start));
    }
    parts.push(
      <strong key={start} className="composer-mention-match">
        {text.slice(start, end)}
      </strong>
    );
    cursor = end;
  }
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
};

/** A file name cut in the middle, like everywhere else, with the letters that matched in bold. */
function MatchedName({ name, query }: { name: string; query: string }) {
  const [head, tail] = splitName(name);
  const ranges = findQueryMatches(name, query);
  return (
    <span className="composer-menu-title flex">
      {head ? (
        <span className="min-w-0 truncate whitespace-pre">{emphasize(head, 0, ranges)}</span>
      ) : null}
      <span className={head ? "shrink-0 whitespace-pre" : "min-w-0 truncate whitespace-pre"}>
        {emphasize(tail, head.length, ranges)}
      </span>
    </span>
  );
}

const formatDay = (value: string): string => {
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp)
    ? new Date(timestamp).toLocaleDateString([], { month: "short", day: "numeric" })
    : "";
};

const describeFile = (resource: ResourceRecord, name: string, query: string): string => {
  const needle = query.trim().toLowerCase();
  const address = resource.source_uri ?? "";
  if (needle && !name.toLowerCase().includes(needle) && address.toLowerCase().includes(needle)) {
    return address;
  }
  // An extension already says what the file is.
  const kind = /\.[a-z0-9]{1,5}$/i.test(name) ? "" : (resource.resource_kind ?? "");
  return [
    kind ? kind.charAt(0).toUpperCase() + kind.slice(1).toLowerCase() : "",
    formatBytes(resource.size_bytes),
    formatDay(resource.created_at),
  ]
    .filter(Boolean)
    .join(" · ");
};

/** A file from the library: its name, and what tells it from another with the same name. */
export function ComposerFile({ resource, query }: { resource: ResourceRecord; query: string }) {
  const name = resourceDisplayName(resource);
  return (
    <>
      <File className="composer-menu-icon" aria-hidden="true" />
      <span className="composer-menu-body">
        <MatchedName name={name} query={query} />
        <span className="composer-menu-detail">{describeFile(resource, name, query)}</span>
      </span>
    </>
  );
}

/** Both lists search the same library, so both say the same when it does not answer. */
export function ComposerMenuProblem({
  children,
  details,
}: {
  children: ReactNode;
  details?: string | null;
}) {
  return (
    <Problem className="p-3" title="Your library could not be searched." details={details}>
      {children}
    </Problem>
  );
}

export function ComposerMenuLoading({ label }: { label: string }) {
  return (
    <div role="presentation">
      {["w-2/5", "w-3/5", "w-1/3"].map((width) => (
        <div key={width} className="composer-menu-row">
          <Skeleton className="size-4 shrink-0" />
          <Skeleton className={`h-3 ${width}`} />
        </div>
      ))}
      <LoadingWords className="px-3 py-2">{label}</LoadingWords>
    </div>
  );
}
