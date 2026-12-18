import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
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
  const openTab = (next: string) => {
    setTab(next);
    if (next === "versions") setVersionsSeen(true);
  };
  return (
    <section className="training-workspace">
      <div className="training-workspace-inner">
        <header className="training-workspace-heading">
          <h1>Training</h1>
          <span>
            RareSpot <span aria-hidden>/</span> prairie dogs &amp; burrows
          </span>
        </header>
        <Tabs value={tab} onValueChange={openTab}>
          <TabsList className="training-workspace-tabs" aria-label="Training workspace">
            <TabsTrigger value="review">Review</TabsTrigger>
            <TabsTrigger value="versions">Training &amp; versions</TabsTrigger>
          </TabsList>
          <TabsContent value="review" forceMount hidden={tab !== "review"}>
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
              <p className="training-review-help">Sign in to load your annotation review pool.</p>
            )}
          </TabsContent>
          <TabsContent
            value="versions"
            className="training-workspace-operations"
            forceMount
            hidden={tab !== "versions"}
          >
            <div className="review-source-select">
              <span>Training images</span>
              <div role="group" aria-label="Training images" className="training-review-segment">
                <Button
                  size="sm"
                  variant="ghost"
                  aria-pressed={source === "review"}
                  onClick={() => setSource("review")}
                >
                  My reviews
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  aria-pressed={source === "bisque"}
                  onClick={() => setSource("bisque")}
                >
                  BisQue
                </Button>
              </div>
            </div>
            {versionsSeen && (
              <TrainingOperations
                key={source + props.ownerScope}
                apiClient={props.apiClient}
                isAdmin={props.isAdmin}
                reviewPool={source === "review"}
                active={tab === "versions"}
                onReview={() => openTab("review")}
              />
            )}
          </TabsContent>
        </Tabs>
      </div>
    </section>
  );
}
