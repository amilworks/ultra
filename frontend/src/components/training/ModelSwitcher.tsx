// Which model this tab is about, shown even when there is only one.

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { TrainingModelRecord } from "../../types";

export function ModelSwitcher({
  models,
  selected,
  onSelect,
}: {
  models: TrainingModelRecord[];
  selected: string;
  onSelect: (key: string) => void;
}) {
  if (models.length === 0) {
    return null;
  }
  return (
    <Select value={selected} onValueChange={onSelect}>
      <SelectTrigger aria-label="Model" className="max-w-full min-w-0 *:data-[slot=select-value]:block *:data-[slot=select-value]:truncate">
        <SelectValue placeholder="Choose a model" />
      </SelectTrigger>
      <SelectContent>
        {models.map((model) => (
          <SelectItem key={model.key} value={model.key}>
            {model.name}
            {!model.supports_training ? " · comparisons only" : ""}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
