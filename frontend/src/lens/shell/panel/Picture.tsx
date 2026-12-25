/** The pictures of a store that holds several. */
import { ViewerPanelSelect } from "@/components/viewer/ViewerPanel";
import { useLens } from "../context";

export function Picture() {
  const { session, picture, controller, portal } = useLens();
  const { images } = session.file.opened;
  if (images.length < 2) return null;
  return (
    <ViewerPanelSelect
      label="Picture"
      value={picture}
      options={images.map(({ path, name }) => ({ value: path, label: name || path }))}
      onValueChange={(path) => controller.openPicture(path)}
      container={portal}
    />
  );
}
