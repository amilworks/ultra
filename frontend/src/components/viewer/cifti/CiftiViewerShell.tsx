import { useCallback, useEffect, useMemo, useState } from "react";
import { Download } from "lucide-react";

import { Button } from "@/components/ui/button";
import { LoadingWords } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tip } from "@/components/ui/tooltip";
import type { ApiClient } from "@/lib/api";
import type { CiftiCarpetResponse, CiftiConnectivityResponse, UploadViewerInfo } from "@/types";

import { CiftiCarpet } from "./CiftiCarpet";
import { CiftiConnectivity } from "./CiftiConnectivity";
import "./cifti-viewer.css";

type CiftiView = "carpet" | "connectivity";

type Props = {
  viewerInfo: UploadViewerInfo;
  apiClient: ApiClient;
};

const VIEW_LABEL: Record<CiftiView, string> = {
  carpet: "Carpet plot",
  connectivity: "Connectivity",
};

// The CIFTI grayordinate viewer: renders the data MATRIX (no brain surfaces). A
// timeseries offers the carpet plot + a computed connectivity matrix; a *conn
// file offers the stored connectivity matrix; scalars/labels offer the carpet.
export function CiftiViewerShell({ viewerInfo, apiClient }: Props) {
  const cifti = viewerInfo.cifti;
  const fileId = viewerInfo.file_id;
  const views = useMemo<CiftiView[]>(() => {
    const v = (cifti?.views ?? []).filter((x): x is CiftiView => x === "carpet" || x === "connectivity");
    return v.length > 0 ? v : ["carpet"];
  }, [cifti]);

  const [rawView, setView] = useState<CiftiView>(views[0]);
  // The shell is keyed by file id, so `views` never changes under a mounted
  // instance — but guard anyway so a bad state never requests a missing view.
  const view = views.includes(rawView) ? rawView : views[0];
  const [carpet, setCarpet] = useState<CiftiCarpetResponse | null>(null);
  const [conn, setConn] = useState<CiftiConnectivityResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  // Fetch the active view's payload once and cache it in state. We guard on the
  // cached value (not a "requested" set) so React StrictMode's mount/unmount/mount
  // in dev can't strand us: the throwaway mount's fetch is cancelled, and the real
  // mount still fetches because the cache is empty. Switching tabs reuses state.
  useEffect(() => {
    // Already cached (e.g. toggled back to this tab): don't refetch. This guard
    // also prevents an infinite loop, since carpet/conn are effect deps.
    const already = view === "carpet" ? carpet : conn;
    if (already) return;
    let cancelled = false;
    // Fetch inside an async closure (not the effect body) so the error
    // setState call isn't flagged as synchronous-in-effect.
    const run = async () => {
      setError(null);
      try {
        if (view === "carpet") {
          const r = await apiClient.getCiftiCarpet(fileId);
          if (!cancelled) setCarpet(r);
        } else {
          const r = await apiClient.getCiftiConnectivity(fileId);
          if (!cancelled) setConn(r);
        }
      } catch (e: unknown) {
        if (!cancelled) setError(e instanceof Error ? e.message : "The matrix could not be read.");
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [view, fileId, apiClient, carpet, conn, reloadKey]);

  const retry = useCallback(() => {
    setError(null);
    setReloadKey((k) => k + 1);
  }, []);

  const downloadUrl = cifti?.service_urls?.download;

  const renderView = (shown: CiftiView) => {
    if (shown === "carpet" && carpet) {
      return <CiftiCarpet carpet={carpet} />;
    }
    if (shown === "connectivity" && conn) {
      return <CiftiConnectivity conn={conn} />;
    }
    if (error) {
      return (
        <Problem
          className="viewer-problem"
          title={`The ${VIEW_LABEL[shown].toLowerCase()} couldn’t be loaded`}
          details={error}
          actions={
            <Button type="button" variant="outline" onClick={retry}>
              Try again
            </Button>
          }
        />
      );
    }
    return (
      <div className="viewer-stage viewer-stage-message" aria-busy="true">
        <LoadingWords>{`Loading ${VIEW_LABEL[shown].toLowerCase()}…`}</LoadingWords>
      </div>
    );
  };

  return (
    <section className="viewer-shell" aria-label="CIFTI viewer">
      <Tabs value={view} onValueChange={(next) => setView(next as CiftiView)} className="viewer-surface-tabs">
        <div className="viewer-surface-toolbar">
          {views.length > 1 ? (
            <TabsList variant="segment" aria-label="CIFTI view">
              {views.map((option) => (
                <TabsTrigger key={option} value={option}>
                  {VIEW_LABEL[option]}
                </TabsTrigger>
              ))}
            </TabsList>
          ) : null}
          {downloadUrl ? (
            <Tip label="Download original" side="bottom" align="end">
              <Button asChild variant="ghost" size="icon" className="viewer-toolbar-end">
                <a href={downloadUrl} aria-label="Download original">
                  <Download aria-hidden="true" />
                </a>
              </Button>
            </Tip>
          ) : null}
        </div>
        {views.map((option) => (
          <TabsContent
            key={option}
            value={option}
            className="viewer-panes"
            tabIndex={-1}
            data-viewer-panel={(option === "carpet" ? carpet : conn) ? "true" : undefined}
          >
            {renderView(option)}
          </TabsContent>
        ))}
      </Tabs>
    </section>
  );
}
