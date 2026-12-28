"""add safety-by-design pipeline tables and columns

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-28 12:30:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    modality_pg = postgresql.ENUM(
        "chest_xray", "bone_xray", "brain_mri",
        name="modalitytype",
        create_type=False,
    )
    quality_pg = postgresql.ENUM(
        "PENDING", "PASS", "FAIL",
        name="imagequalitystatus",
        create_type=False,
    )
    pred_status_pg = postgresql.ENUM(
        "PENDING", "PREDICT", "RETAKE_REQUIRED", "ABSTAIN", "AI_FAILED",
        name="predictionstatus",
        create_type=False,
    )

    if dialect == "postgresql":
        # Tambahkan nilai enum baru pada examinationstatus (PostgreSQL memerlukan autocommit)
        with op.get_context().autocommit_block():
            for val in ("processing", "retake_required", "ai_failed", "assignment_pending"):
                op.execute(f"ALTER TYPE examinationstatus ADD VALUE IF NOT EXISTS '{val}'")

        modality_pg.create(bind, checkfirst=True)
        quality_pg.create(bind, checkfirst=True)
        pred_status_pg.create(bind, checkfirst=True)

    modality_type = modality_pg.with_variant(
        sa.Enum("chest_xray", "bone_xray", "brain_mri", name="modalitytype"),
        "sqlite",
    )
    quality_type = quality_pg.with_variant(
        sa.Enum("PENDING", "PASS", "FAIL", name="imagequalitystatus"),
        "sqlite",
    )
    pred_status_type = pred_status_pg.with_variant(
        sa.Enum("PENDING", "PREDICT", "RETAKE_REQUIRED", "ABSTAIN", "AI_FAILED", name="predictionstatus"),
        "sqlite",
    )

    # 1. Perluas tabel examinations
    with op.batch_alter_table("examinations") as batch_op:
        batch_op.add_column(sa.Column("expected_modality", modality_type, nullable=True))
        batch_op.add_column(
            sa.Column(
                "image_quality_status",
                quality_type,
                server_default="PENDING",
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column(
                "prediction_status",
                pred_status_type,
                server_default="PENDING",
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("failure_reason", sa.String(length=64), nullable=True))

    op.create_index(
        op.f("ix_examinations_image_quality_status"),
        "examinations",
        ["image_quality_status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_examinations_prediction_status"),
        "examinations",
        ["prediction_status"],
        unique=False,
    )

    # 2. Buat tabel examination_images (riwayat upload & IQA untuk audit retake)
    op.create_table(
        "examination_images",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("examination_id", sa.Integer(), nullable=False),
        sa.Column("attempt_number", sa.Integer(), server_default="1", nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("image_path", sa.String(length=500), nullable=False),
        sa.Column("mime_type", sa.String(length=100), nullable=False),
        sa.Column("file_size", sa.Integer(), nullable=False),
        sa.Column("sha256_hash", sa.String(length=64), nullable=True),
        sa.Column("image_width", sa.Integer(), nullable=True),
        sa.Column("image_height", sa.Integer(), nullable=True),
        sa.Column("expected_modality", sa.String(length=32), nullable=True),
        sa.Column("declared_modality", sa.String(length=32), nullable=True),
        sa.Column("quality_status", quality_type, server_default="PENDING", nullable=False),
        sa.Column("quality_score", sa.Float(), nullable=True),
        sa.Column("failure_reason", sa.String(length=64), nullable=True),
        sa.Column("quality_details", sa.JSON(), nullable=True),
        sa.Column("inference_attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("uploaded_by", sa.Integer(), nullable=True),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["examination_id"], ["examinations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["uploaded_by"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_examination_images_examination_id"),
        "examination_images",
        ["examination_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_examination_images_quality_status"),
        "examination_images",
        ["quality_status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_examination_images_is_active"),
        "examination_images",
        ["is_active"],
        unique=False,
    )

    # 3. Perluas tabel ai_predictions (dukungan ABSTAIN, uncertainty, referensi image)
    with op.batch_alter_table("ai_predictions") as batch_op:
        batch_op.alter_column(
            "model_version",
            existing_type=sa.String(length=50),
            type_=sa.String(length=100),
            existing_nullable=False,
        )
        batch_op.alter_column(
            "predicted_result",
            existing_type=postgresql.ENUM("positive", "negative", name="predictionresult", create_type=False)
            .with_variant(sa.Enum("positive", "negative", name="predictionresult"), "sqlite"),
            nullable=True,
        )
        batch_op.alter_column(
            "probability",
            existing_type=sa.Float(),
            nullable=True,
        )
        batch_op.add_column(sa.Column("examination_image_id", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column(
                "prediction_status",
                pred_status_type,
                server_default="PREDICT",
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("abstain_reason", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("uncertainty_score", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("raw_probability", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("uncertainty_details", sa.JSON(), nullable=True))
        batch_op.add_column(
            sa.Column(
                "requires_radiologist_review",
                sa.Boolean(),
                server_default=sa.text("true"),
                nullable=False,
            )
        )
        batch_op.create_foreign_key(
            "fk_ai_predictions_examination_image_id",
            "examination_images",
            ["examination_image_id"],
            ["id"],
            ondelete="SET NULL",
        )

    op.create_index(
        op.f("ix_ai_predictions_prediction_status"),
        "ai_predictions",
        ["prediction_status"],
        unique=False,
    )

    # 4. Buat tabel audit_logs
    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("examination_id", sa.Integer(), nullable=True),
        sa.Column("actor_user_id", sa.Integer(), nullable=True),
        sa.Column("actor_role", sa.String(length=32), nullable=True),
        sa.Column("action", sa.String(length=64), nullable=False),
        sa.Column("previous_status", sa.String(length=32), nullable=True),
        sa.Column("new_status", sa.String(length=32), nullable=True),
        sa.Column("details", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["examination_id"], ["examinations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["actor_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_audit_logs_examination_id"), "audit_logs", ["examination_id"], unique=False)
    op.create_index(op.f("ix_audit_logs_actor_user_id"), "audit_logs", ["actor_user_id"], unique=False)
    op.create_index(op.f("ix_audit_logs_action"), "audit_logs", ["action"], unique=False)

    # 5. Backfill kolom baru untuk baris pemeriksaan lama yang sudah ada
    if dialect == "postgresql":
        op.execute(
            """
            UPDATE examinations
            SET expected_modality = CASE disease_type::text
                WHEN 'pneumonia' THEN 'chest_xray'::modalitytype
                WHEN 'bone_cancer' THEN 'bone_xray'::modalitytype
                WHEN 'brain_tumor' THEN 'brain_mri'::modalitytype
            END
            WHERE expected_modality IS NULL
            """
        )
    else:
        op.execute(
            """
            UPDATE examinations
            SET expected_modality = CASE disease_type
                WHEN 'pneumonia' THEN 'chest_xray'
                WHEN 'bone_cancer' THEN 'bone_xray'
                WHEN 'brain_tumor' THEN 'brain_mri'
            END
            WHERE expected_modality IS NULL
            """
        )
    op.execute(
        """
        UPDATE examinations
        SET image_quality_status = 'PASS',
            prediction_status = 'PREDICT'
        WHERE status IN ('analyzed', 'verified', 'finalized')
        """
    )


def downgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    op.drop_index(op.f("ix_audit_logs_action"), table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_actor_user_id"), table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_examination_id"), table_name="audit_logs")
    op.drop_table("audit_logs")

    op.drop_index(op.f("ix_ai_predictions_prediction_status"), table_name="ai_predictions")
    with op.batch_alter_table("ai_predictions") as batch_op:
        batch_op.drop_constraint("fk_ai_predictions_examination_image_id", type_="foreignkey")
        batch_op.drop_column("requires_radiologist_review")
        batch_op.drop_column("uncertainty_details")
        batch_op.drop_column("raw_probability")
        batch_op.drop_column("uncertainty_score")
        batch_op.drop_column("abstain_reason")
        batch_op.drop_column("prediction_status")
        batch_op.drop_column("examination_image_id")
        batch_op.alter_column("probability", existing_type=sa.Float(), nullable=False)
        batch_op.alter_column(
            "predicted_result",
            existing_type=postgresql.ENUM("positive", "negative", name="predictionresult", create_type=False)
            .with_variant(sa.Enum("positive", "negative", name="predictionresult"), "sqlite"),
            nullable=False,
        )
        batch_op.alter_column(
            "model_version",
            existing_type=sa.String(length=100),
            type_=sa.String(length=50),
            existing_nullable=False,
        )

    op.drop_index(op.f("ix_examination_images_is_active"), table_name="examination_images")
    op.drop_index(op.f("ix_examination_images_quality_status"), table_name="examination_images")
    op.drop_index(op.f("ix_examination_images_examination_id"), table_name="examination_images")
    op.drop_table("examination_images")

    op.drop_index(op.f("ix_examinations_prediction_status"), table_name="examinations")
    op.drop_index(op.f("ix_examinations_image_quality_status"), table_name="examinations")
    with op.batch_alter_table("examinations") as batch_op:
        batch_op.drop_column("failure_reason")
        batch_op.drop_column("prediction_status")
        batch_op.drop_column("image_quality_status")
        batch_op.drop_column("expected_modality")

    if dialect == "postgresql":
        for enum_name in ("predictionstatus", "imagequalitystatus", "modalitytype"):
            op.execute(f"DROP TYPE IF EXISTS {enum_name}")
