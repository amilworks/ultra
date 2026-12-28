package resources

import (
	"time"
)

// The folders inside the upload folder. The workers know them too.
const (
	DerivedDir                    = "derived"
	metaDir                       = ".meta"
	resourceLockDir               = ".locks"
	resourceTombstoneDir          = ".tombstones"
	resourceStagingDir            = ".staging"
	resourcePermanentTombstoneDir = "permanent"
	resourceSoftDeleteFenceDir    = "deleted"
	resourceTerminalCleanupDir    = "cleanup"
	BundlesDir                    = "bundles"
	recoveryDir                   = ".catalog-reconcile"
)

const resourceLifecycleCommitResolutionTimeout = 2 * time.Second
