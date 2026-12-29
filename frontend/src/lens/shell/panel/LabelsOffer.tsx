/** Offers the colours of labels for numbers that look as if they stood for objects. */
import { Button } from "@/components/ui/button";
import { isOpenToLabels } from "../../model/labels";
import { useStore } from "../../store";
import { useLens } from "../context";

export function LabelsOffer() {
  const { session, controller } = useLens();
  const { file, windows } = session;
  const isOpen = useStore(session.state, (state) => isOpenToLabels(file, state));
  const looksSo = useStore(windows.findings, ([only]) => only.looksLikeLabels === true);
  if (!isOpen || !looksSo) return null;
  return (
    <div className="flex min-h-(--control-in) flex-wrap items-center justify-end gap-2">
      <p className="mr-auto text-body text-muted-foreground">These may be object numbers</p>
      <Button size="sm" variant="ghost" onClick={() => controller.setMeaning("labels")}>
        Show as labels
      </Button>
    </div>
  );
}
