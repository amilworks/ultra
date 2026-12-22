import type { ComponentProps, CSSProperties, ReactNode } from "react";

import { Readout, ReadoutText } from "@/components/ui/readout";

import { ViewerPanel, ViewerPanelFacts, ViewerPanelGroup } from "../ViewerPanel";

/* What the two matrix views share: the plot, the values under the pointer, and the panel beside it. */

/** The values under the pointer, on glass because they lie over the data. */
export function CiftiHover({
  x,
  y,
  color,
  value,
  children,
}: {
  x: number;
  y: number;
  color: string;
  value: ReactNode;
  children: ReactNode;
}) {
  const place = { "--cifti-hover-x": `${x}px`, "--cifti-hover-y": `${y}px` } as CSSProperties;
  return (
    <Readout className="cifti-hover" style={place}>
      <ReadoutText>
        <span className="cifti-hover-swatch" style={{ background: color }} />
        {value}
      </ReadoutText>
      <ReadoutText>{children}</ReadoutText>
    </Readout>
  );
}

export function CiftiStage({ square = false, children }: { square?: boolean; children: ReactNode }) {
  return <div className={square ? "cifti-stage cifti-stage-square" : "cifti-stage"}>{children}</div>;
}

export function CiftiPanel({
  facts,
  children,
}: {
  facts: ComponentProps<typeof ViewerPanelFacts>["rows"];
  children?: ReactNode;
}) {
  return (
    <ViewerPanel aria-label="Matrix">
      {children}
      <ViewerPanelGroup title="Data">
        <ViewerPanelFacts rows={facts} />
      </ViewerPanelGroup>
      <p className="text-caption text-muted-foreground">
        Showing the CIFTI data matrix. The anatomical surface render (grayordinates on the cortical surface)
        needs the matching meshes. Open the original in Connectome Workbench for that.
      </p>
    </ViewerPanel>
  );
}
