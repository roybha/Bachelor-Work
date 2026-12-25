from sqlalchemy import select
# Імпортуємо наш готовий двигун та креслення таблиць
from legacy_web.app.services.database_service import DatabaseService
from legacy_web.app.models.db_models import Camera, ObjectClass


def seed_database():
    print("Починаємо заповнення бази даних...")
    # 1. Створюємо екземпляр сервісу!
    db = DatabaseService()
    # Відкриваємо сесію
    with db.session_factory() as session:
        try:
            # ==========================================
            # 1. ДОДАЄМО ВАШУ ВЕБ-КАМЕРУ
            # ==========================================
            # Перевіряємо, чи немає вже камери з ID=1
            camera = session.execute(select(Camera).where(Camera.id == 1)).scalar_one_or_none()

            if not camera:
                # ТУТ: Ви можете замінити "127.0.0.1" на реальний IP з команди ipconfig
                new_camera = Camera(
                    name="Вбудована веб-камера ноутбука",
                    ip_address="127.0.0.1",
                    status="active"
                )
                session.add(new_camera)
                print("✅ Камеру ноутбука успішно додано.")
            else:
                print("ℹ️ Камера вже існує в базі.")

            # ==========================================
            # 2. ДОДАЄМО КЛАСИ ВІЙСЬКОВОЇ ТЕХНІКИ
            # ==========================================
            # Сюди впишіть ті назви класів, які реально повертає ваша модель YOLO
            classes_to_add = [
                {"class_name": "tank", "category": "Tank"},  # Додали цей рядок
                {"class_name": "artillery", "category": "Artillery"},
                {"class_name": "helicopter", "category": "Aircraft"},
                {"class_name": "truck", "category": "Truck"}
            ]

            for cls_data in classes_to_add:
                # Перевіряємо, чи є вже такий клас
                existing_class = session.execute(
                    select(ObjectClass).where(ObjectClass.class_name == cls_data["class_name"])
                ).scalar_one_or_none()

                if not existing_class:
                    new_class = ObjectClass(
                        class_name=cls_data["class_name"],
                        category=cls_data["category"]
                    )
                    session.add(new_class)
                    print(f"✅ Клас '{cls_data['class_name']}' успішно додано.")
                else:
                    print(f"ℹ️ Клас '{cls_data['class_name']}' вже існує.")

            # Фіксуємо всі зміни в БД
            session.commit()
            print("\n🎉 Базу даних успішно заповнено базовими даними!")

        except Exception as e:
            session.rollback()
            print(f"❌ Сталася помилка: {e}")


if __name__ == "__main__":
    seed_database()