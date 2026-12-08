"""Unified ROS runtime abstraction supporting genuine `rospy` on Ubuntu and standalone mode."""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    if os.environ.get("MEDBOT_MOCK_ROS", "0") == "1":
        raise ImportError("Mock ROS forced via MEDBOT_MOCK_ROS=1")
    import rospy  # type: ignore[import-not-found]
    from geometry_msgs.msg import Twist as RosTwist  # type: ignore[import-not-found]
    from std_msgs.msg import String as RosString  # type: ignore[import-not-found]

    ROS_AVAILABLE = True
except ImportError:
    rospy = None
    RosTwist = None
    RosString = None
    ROS_AVAILABLE = False


@dataclass
class TwistMsg:
    """Lightweight velocity command mirroring `geometry_msgs/Twist`."""

    linear_x: float = 0.0
    angular_z: float = 0.0


@dataclass
class JsonTopicMsg:
    """Structured JSON payload carrier mirroring `std_msgs/String` / custom ROS topics."""

    data: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.data)

    @classmethod
    def from_json(cls, raw: str) -> "JsonTopicMsg":
        return cls(data=json.loads(raw))


class InProcessBus:
    """Thread-safe pub/sub and service bus mimicking ROS Master topic routing."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: Dict[str, List[Callable[[Any], None]]] = defaultdict(list)
        self._services: Dict[str, Callable[[Any], Any]] = {}
        self._latest: Dict[str, Any] = {}

    def publish(self, topic: str, msg: Any) -> None:
        with self._lock:
            self._latest[topic] = msg
            callbacks = list(self._subscribers.get(topic, []))
        for cb in callbacks:
            try:
                cb(msg)
            except Exception as exc:
                logger.exception("Subscriber error on %s: %s", topic, exc)

    def subscribe(self, topic: str, callback: Callable[[Any], None]) -> None:
        with self._lock:
            self._subscribers[topic].append(callback)

    def register_service(self, name: str, handler: Callable[[Any], Any]) -> None:
        with self._lock:
            self._services[name] = handler

    def call_service(self, name: str, request: Any) -> Any:
        with self._lock:
            handler = self._services.get(name)
        if handler is None:
            raise RuntimeError(f"Service '{name}' is not registered on bus")
        return handler(request)

    def latest(self, topic: str) -> Any:
        with self._lock:
            return self._latest.get(topic)


class RosPublisherHandle:
    """Topic publisher wrapper dispatching to either `rospy.Publisher` or `InProcessBus`."""

    def __init__(self, topic: str, msg_kind: str, bus: Optional[InProcessBus], ros_pub: Any = None) -> None:
        self.topic = topic
        self.msg_kind = msg_kind
        self.bus = bus
        self.ros_pub = ros_pub

    def publish(self, payload: Any) -> None:
        if self.ros_pub is not None:
            if self.msg_kind == "twist" and isinstance(payload, TwistMsg):
                msg = RosTwist()
                msg.linear.x = float(payload.linear_x)
                msg.angular.z = float(payload.angular_z)
                self.ros_pub.publish(msg)
                return
            if self.msg_kind == "json":
                raw = payload.to_json() if isinstance(payload, JsonTopicMsg) else json.dumps(payload)
                self.ros_pub.publish(RosString(data=raw))
                return
            self.ros_pub.publish(payload)
            return

        if self.bus is not None:
            if self.msg_kind == "json" and not isinstance(payload, JsonTopicMsg):
                payload = JsonTopicMsg(data=payload)
            self.bus.publish(self.topic, payload)


class RosNodeRuntime:
    """Node runtime wrapper bridging ROS Noetic and standalone multi-threaded simulation."""

    def __init__(self, node_name: str, bus: Optional[InProcessBus] = None) -> None:
        self.node_name = node_name
        self.use_ros = ROS_AVAILABLE and bus is None
        self.bus = bus if bus is not None else (None if self.use_ros else InProcessBus())
        self._stop_event = threading.Event()
        if self.use_ros:
            rospy.init_node(node_name, anonymous=False)

    def publisher(self, topic: str, msg_kind: str = "json", queue_size: int = 10) -> RosPublisherHandle:
        if self.use_ros:
            ros_cls = RosTwist if msg_kind == "twist" else RosString
            return RosPublisherHandle(
                topic=topic,
                msg_kind=msg_kind,
                bus=None,
                ros_pub=rospy.Publisher(topic, ros_cls, queue_size=queue_size),
            )
        return RosPublisherHandle(topic=topic, msg_kind=msg_kind, bus=self.bus)

    def subscriber(self, topic: str, msg_kind: str, callback: Callable[[Any], None]) -> None:
        if self.use_ros:
            ros_cls = RosTwist if msg_kind == "twist" else RosString

            def _adapter(msg: Any) -> None:
                if msg_kind == "twist":
                    callback(TwistMsg(linear_x=float(msg.linear.x), angular_z=float(msg.angular.z)))
                elif msg_kind == "json":
                    callback(JsonTopicMsg.from_json(msg.data))
                else:
                    callback(msg)

            rospy.Subscriber(topic, ros_cls, _adapter)
            return

        assert self.bus is not None
        self.bus.subscribe(topic, callback)

    def is_shutdown(self) -> bool:
        if self.use_ros:
            return rospy.is_shutdown()
        return self._stop_event.is_set()

    def stop(self) -> None:
        self._stop_event.set()

    def sleep(self, seconds: float) -> None:
        if self.use_ros:
            rospy.sleep(seconds)
        else:
            self._stop_event.wait(timeout=seconds)

    def loginfo(self, msg: str) -> None:
        if self.use_ros:
            rospy.loginfo("[%s] %s", self.node_name, msg)
        else:
            logger.info("[%s] %s", self.node_name, msg)

    def logwarn(self, msg: str) -> None:
        if self.use_ros:
            rospy.logwarn("[%s] %s", self.node_name, msg)
        else:
            logger.warning("[%s] %s", self.node_name, msg)

    def spin(self) -> None:
        if self.use_ros:
            rospy.spin()
        else:
            while not self._stop_event.is_set():
                time.sleep(0.05)
