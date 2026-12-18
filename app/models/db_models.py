from sqlalchemy import (String, Integer, Numeric, DateTime, JSON, ForeignKey)
from sqlalchemy.orm import Mapped, mapped_column, DeclarativeBase
from sqlalchemy.sql import func
import datetime

class Base(DeclarativeBase):
    pass

class Camera(Base):
    __tablename__ = 'cameras'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    ip_address: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)

class ObjectClass(Base):
    __tablename__ = 'object_classes'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    category: Mapped[str] = mapped_column(String, nullable=False)
    class_name: Mapped[str] = mapped_column(String, nullable=False)

class Detection(Base):
    __tablename__ = 'detections'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[int] = mapped_column(Integer, ForeignKey('cameras.id', ondelete='CASCADE'))
    class_id: Mapped[int] = mapped_column(Integer, ForeignKey('object_classes.id', ondelete='CASCADE'))
    confidence: Mapped[float] = mapped_column(Numeric(4,3), nullable=False)
    bbox: Mapped[dict] = mapped_column(JSON, nullable=False)
    detected_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())