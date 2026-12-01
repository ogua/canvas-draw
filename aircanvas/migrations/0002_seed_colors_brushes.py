from django.db import migrations

# Matches the palette and brush range of air_canvas_ml.py
COLORS = [("Blue", "#0000FF"), ("Green", "#00FF00"), ("Red", "#FF0000"), ("Yellow", "#FFFF00")]
BRUSHES = [("Fine", 2), ("Default", 5), ("Medium", 10), ("Bold", 20), ("Marker", 40)]


def seed(apps, schema_editor):
    Color = apps.get_model("aircanvas", "Color")
    Brush = apps.get_model("aircanvas", "Brush")
    for name, hex_value in COLORS:
        Color.objects.get_or_create(name=name, defaults={"hex_value": hex_value})
    for name, size in BRUSHES:
        Brush.objects.get_or_create(name=name, size=size)


def unseed(apps, schema_editor):
    apps.get_model("aircanvas", "Color").objects.filter(name__in=[c[0] for c in COLORS]).delete()
    apps.get_model("aircanvas", "Brush").objects.filter(name__in=[b[0] for b in BRUSHES]).delete()


class Migration(migrations.Migration):

    dependencies = [
        ("aircanvas", "0001_initial"),
    ]

    operations = [
        migrations.RunPython(seed, unseed),
    ]
