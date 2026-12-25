import { useState } from "react";
import { ScreenHeader, ScreenToolbar } from "@/components/layout/ScreenHeader";
import { EmptyState } from "@/components/ui/empty-state";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { ApiClient } from "@/lib/api";
import type { ResourceRecord } from "@/types";
import { ReviewWorkspace } from "./training/ReviewWorkspace";
import { TrainingOperations } from "./training/TrainingOperations";
import "./training/training-review.css";

type TrainingDashboardProps = {
  apiClient: ApiClient;
  resources: ResourceRecord[];
  resourcesLoading: boolean;
  resourcesError: string | null;
  isAdmin: boolean;
  ownerScope: string | null;
};

export function TrainingDashboard(props: TrainingDashboardProps) {
  const [tab, setTab] = useState("review");
  // Training & versions mounts on first visit and then stays mounted, like
  // Review: its last-visit digest and in-flight sync tracking belong to the
  // Training panel's lifetime, not to each tab switch.
  const [versionsSeen, setVersionsSeen] = useState(false);
  const [source, setSource] = useState<"review" | "bisque">("review");
  const [toolbar, setToolbar] = useState<HTMLElement | null>(null);
  const openTab = (next: string) => {
    setTab(next);
    if (next === "versions") setVersionsSeen(true);
  };
  return (
    <section className="training-workspace flex min-h-0 flex-1 flex-col overflow-y-auto bg-background px-(--gutter) pb-6">
      <ScreenHeader title="Training" context="RareSpot · prairie dogs & burrows" />
      <Tabs value={tab} onValueChange={openTab}>
        {/* On a phone the hairline runs from edge to edge, under the top bar. */}
        <TabsList
          aria-label="Training workspace"
          className="max-md:-mx-(--gutter) max-md:w-[calc(100%+2*var(--gutter))] max-md:bg-size-[100%_1px] max-md:px-[calc(var(--gutter)-var(--tab-pad))]"
        >
          <TabsTrigger value="review">Review</TabsTrigger>
          <TabsTrigger value="versions">Training &amp; versions</TabsTrigger>
        </TabsList>
        {/* Each panel holds controls of its own, so Tab goes to those and not to the panel around them. */}
        <TabsContent
          value="review"
          tabIndex={-1}
          className="pt-3 md:pt-(--lead)"
          forceMount
          hidden={tab !== "review"}
        >
          {props.ownerScope ? (
            <ReviewWorkspace
              key={props.ownerScope}
              apiClient={props.apiClient}
              resources={props.resources}
              resourcesLoading={props.resourcesLoading}
              resourcesError={props.resourcesError}
              ownerScope={props.ownerScope}
              active={tab === "review"}
              onOpenTraining={() => openTab("versions")}
            />
          ) : (
            <EmptyState title="Sign in to review images">Your annotations are kept with your account.</EmptyState>
          )}
        </TabsContent>
        <TabsContent
          value="versions"
          tabIndex={-1}
          className="grid grid-cols-[minmax(0,1fr)] gap-6 pt-3 md:pt-(--lead)"
          forceMount
          hidden={tab !== "versions"}
        >
          <ScreenToolbar className="flex-wrap gap-3">
            <span id="training-images-source" className="text-body text-muted-foreground">
              Training images
            </span>
            <ToggleGroup
              type="single"
              aria-labelledby="training-images-source"
              value={source}
              onValueChange={(next) => next && setSource(next as typeof source)}
            >
              <ToggleGroupItem value="review">My reviews</ToggleGroupItem>
              <ToggleGroupItem value="bisque">BisQue</ToggleGroupItem>
            </ToggleGroup>
            {/* Which BisQue model, and its sync. The view below fills it. */}
            <div
              ref={setToolbar}
              className="flex min-w-0 flex-1 basis-(--frame-list) items-center justify-between gap-2 empty:hidden"
            />
          </ScreenToolbar>
          {versionsSeen && (
            <TrainingOperations
              key={source + props.ownerScope}
              apiClient={props.apiClient}
              isAdmin={props.isAdmin}
              reviewPool={source === "review"}
              active={tab === "versions"}
              toolbar={toolbar}
              onReview={() => openTab("review")}
            />
          )}
        </TabsContent>
      </Tabs>
    </section>
  );
}
