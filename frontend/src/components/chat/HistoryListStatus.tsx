import { Button } from "@/components/ui/button";
import { Loading } from "@/components/ui/loading";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";

export type HistoryListState = "loading" | "failed" | "ready";

/** What the list of chats says while it has none to show, the same in the open sidebar and in the folded one.
    "No chats yet" is only for a list that arrived: anywhere else it would read as an empty account. */
export function HistoryListStatus({ state }: { state: HistoryListState }) {
  if (state === "failed") {
    return (
      <div className="flex items-center justify-between pl-3 text-body text-muted-foreground">
        <p role="status">Couldn’t load your chats</p>
        <Button type="button" variant="ghost" onClick={() => window.location.reload()}>
          Reload
        </Button>
      </div>
    );
  }
  if (state === "loading") {
    return (
      <Loading label="Loading chats…" className="gap-0 px-3">
        {["w-4/5", "w-3/5", "w-2/3", "w-1/2"].map((width) => (
          <div key={width} className="flex h-(--control) items-center">
            <Skeleton className={cn("h-3.5", width)} />
          </div>
        ))}
      </Loading>
    );
  }
  return (
    <p className="flex h-(--control) items-center px-3 text-body text-muted-foreground">No chats yet</p>
  );
}
