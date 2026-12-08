std_msgs/Header header
SoundSource source
string[] listener_id
float64[] listener_position   # L x 3, x y z
float32[] distance_m
float32[] bearing_rad
float32[] received_level_db
float32[] threshold_db
float32[] direct_delay_s
bool[] audible
bool[] occluded
bool[] stopped                # the listener's output of this source ended
string[] source_zone
string[] listener_zone
string[] backend
bool[] used_fallback
string[] fallback_reason
uint32[] portal_offset        # L + 1, listener i owns portal_*[off[i]:off[i+1]]
string[] portal_ids
float64[] portal_positions    # P x 3, x y z
uint32[] zone_offset          # L + 1, listener i owns traversed_zones rows
string[] traversed_zones
float32[] route_loss_db
string[] rir_key
