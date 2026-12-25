from legacy_web.app.utils.logger import logger
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from legacy_web.app.models.db_models import Base, ObjectClass, Detection


class  DatabaseService:
    CONNECTION_STRING = "postgresql+psycopg2://postgres:postgres@localhost:5432/detection_db"
    def __init__(self, connection_string=CONNECTION_STRING):
        self.engine = create_engine(connection_string, echo=True)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False
        )

    def init_models(self):
        logger.info('Launch server and initiating models')
        Base.metadata.create_all(self.engine)

    def write_detections(self, detections: list[dict], camera_id : int):
        with self.session_factory() as session:
            try:
                counter = 0
                unique_names = list(set(d['class_name'] for d in detections))
                query = select(ObjectClass).where(ObjectClass.class_name.in_(unique_names))
                found_objects = session.execute(query).scalars().all()
                class_map = {obj.class_name: obj.id for obj in found_objects}
                for detection in detections:

                    class_id = class_map.get(detection['class_name'])

                    if not class_id:
                        logger.warning(f"Object class '{detection['class_name']}' not found in database")
                        continue

                    new_detection = Detection(
                        camera_id=camera_id,
                        class_id=class_id,
                        confidence=detection['confidence'],
                        bbox=detection['bbox']
                    )

                    session.add(new_detection)
                    counter += 1

                session.commit()
                logger.info(f'{counter} detections written to database')
            except Exception as e:
                session.rollback()
                logger.error(e)
                raise e