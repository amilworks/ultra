/** A slider for something that is so many times as much. Once is in the middle. */
import { ViewerSlider } from "@/components/viewer/ViewerPanel";
import { factorAt, stepOf } from "../../model/lines";

export function FactorSlider({
  label,
  factor,
  display,
  most,
  onFactorChange,
}: {
  label: string;
  factor: number;
  display: string;
  /** The largest factor. The smallest is as far away on the other side. */
  most: number;
  onFactorChange: (factor: number) => void;
}) {
  return (
    <ViewerSlider
      label={label}
      value={stepOf(factor)}
      display={display}
      min={-stepOf(most)}
      max={stepOf(most)}
      onValueChange={(step) => onFactorChange(factorAt(step))}
    />
  );
}
