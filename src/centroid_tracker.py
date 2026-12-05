import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

class CentroidTracker:
    """Simplest tracker: match old centers to new centers by distance."""
    def __init__(self, max_distance = 80, max_missing = 15):
        self.max_distance = max_distance        #! Pixels: farthar than this = not the same object
        self.max_missing = max_missing      #! frames to remember a vanished object
        self._next_id = 1
        self.centroids = {}         #* id -> (cx, cy)
        self.missing = {}       #* id -> number of frames since last seen
        
    @property
    def total_tracks(self):
        return self._next_id - 1
    
    def update(self, dets):
        """dets: (N, 6) array [x1, y1, x2, y2, conf, cls]. Returns (N, 7): x1, y1, x2, y2, conf, cls, id"""
        
        dets = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
        new_c = np.stack([dets[:, 0] + dets[:, 2] / 2, (dets[:, 1] + dets[:, 3] / 2)], axis=1) if len(dets) else np.empty((0, 2))   # new centroids
        
        
        ids = list(self.centroids.keys())
        det_to_id = {}
        
        if ids and len(new_c):
            old_c = np.array([self.centroids[i] for i in ids])
            dist = cdist(old_c, new_c)
            rows, cols = linear_sum_assignment(dist)
            
            for r, c in zip(rows, cols):
                if dist[r, c] <= self.max_distance:
                    det_to_id[c] = ids[r]
                    
                    
        matched_ids = set(det_to_id.values())
        for tid in ids:
            if tid in matched_ids:
                self.missing[tid] = 0
                
            else:
                self.missing[tid] += 1
                if self.missing[tid] > self.max_missing:
                    del self.centroids[tid], self.missing[tid]
                    
        for c in range(len(dets)):
            if c not in det_to_id:
                det_to_id[c] = self._next_id
                self.missing[self._next_id] = 0
                self._next_id += 1
            self.centroids[det_to_id[c]] = new_c[c]
            
        out = [[*dets[c, :4], det_to_id[c], dets[c, 4], dets[c, 5]] for c in range(len(dets))]
        
        return np.array(out, dtype=np.float32).reshape(-1, 7)
        