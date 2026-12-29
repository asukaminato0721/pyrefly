/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::django_testcase;

django_testcase!(
    test_auto_generated_id_field,
    r#"
from typing import assert_type

from django.db import models

class Reporter(models.Model):
    name = models.CharField(max_length=100)

reporter = Reporter()
assert_type(reporter.id, int)
assert_type(reporter.pk, int)
"#,
);

django_testcase!(
    test_existing_field,
    r#"
from typing import assert_type

from django.db import models

class Reporter(models.Model):
    id : str = "id"

reporter = Reporter()
assert_type(reporter.id, str)
"#,
);

django_testcase!(
    test_custom_pk,
    r#"
from typing import assert_type
from django.db import models
from uuid import UUID

class Article(models.Model):
    uuid = models.UUIDField(primary_key=True)

class B(Article):
    pass

article = Article()
article.id # E: Object of class `Article` has no attribute `id`
assert_type(article.uuid, UUID)
assert_type(article.pk, UUID)

article2 = B()
article2.id # E: Object of class `B` has no attribute `id`
assert_type(article2.uuid, UUID)
assert_type(article2.pk, UUID)
"#,
);

django_testcase!(
    test_abstract_model_charfield_pk,
    r#"
from typing import assert_type
from django.db import models

class StrIdMixin(models.Model):
    id = models.CharField(max_length=36, primary_key=True)
    class Meta:
        abstract = True

class StrIdChildModel(StrIdMixin):
    name = models.CharField(max_length=100)

child = StrIdChildModel()
assert_type(child.id, str)
assert_type(child.pk, str)
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/4995
django_testcase!(
    test_foreign_key_primary_key,
    r#"
from typing import assert_type
from django.db import models

class X(models.Model):
    pass

class Y(models.Model):
    x = models.ForeignKey(X, models.DO_NOTHING, primary_key=True)

class Z(models.Model):
    y = models.ForeignKey(Y, models.DO_NOTHING)

class Child(Y):
    pass

assert_type(Y().x, X)
assert_type(Y().x_id, int)
assert_type(Y().pk, int)
assert_type(Z().y, Y)
assert_type(Z().y_id, int)
assert_type(Child().pk, int)
Y().id  # E: Object of class `Y` has no attribute `id`
"#,
);

django_testcase!(
    test_related_primary_key_chain,
    r#"
from typing import assert_type
from uuid import UUID
from django.db import models

class X(models.Model):
    uuid = models.UUIDField(primary_key=True)

class Y(models.Model):
    x = models.ForeignKey("X", models.DO_NOTHING, primary_key=True)

class Z(models.Model):
    y = models.OneToOneField(Y, models.DO_NOTHING, primary_key=True)

class Reference(models.Model):
    z = models.ForeignKey(Z, models.DO_NOTHING, null=True)

assert_type(Y().pk, UUID)
assert_type(Z().y, Y)
assert_type(Z().y_id, UUID)
assert_type(Z().pk, UUID)
assert_type(Reference().z_id, UUID | None)
"#,
);

// Multiple abstract mixins: the one with primary_key=True must win,
// even if a later base has no custom PK (regression test for #2218).
django_testcase!(
    test_abstract_model_charfield_pk_multiple_mixins,
    r#"
from typing import assert_type
from django.db import models

class StrIdMixin(models.Model):
    id = models.CharField(max_length=36, primary_key=True)
    class Meta:
        abstract = True

class AuditMixin(models.Model):
    created_by = models.CharField(max_length=100)
    class Meta:
        abstract = True

class ConcreteModel(StrIdMixin, AuditMixin):
    name = models.CharField(max_length=100)

obj = ConcreteModel()
assert_type(obj.id, str)
assert_type(obj.pk, str)
"#,
);

// Abstract bases whose stubs omit `Meta.abstract` still get a synthesized `id: int`.
// A child that declares its own `id` primary key should not be flagged as overriding it.
// https://github.com/pyrefly-org/pyrefly/issues/4596
django_testcase!(
    test_custom_id_pk_overrides_synthesized_id,
    r#"
from typing import assert_type
import uuid
from django.contrib.auth.models import AbstractBaseUser, PermissionsMixin
from django.db import models

class User(AbstractBaseUser, PermissionsMixin):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)

class Base(models.Model):
    class Meta:
        abstract = True

class Child(Base):
    id = models.CharField(max_length=36, primary_key=True)

assert_type(User().id, uuid.UUID)
assert_type(User().pk, uuid.UUID)
assert_type(Child().id, str)
assert_type(Child().pk, str)
"#,
);

// An `id` that is not the primary key is still checked against the synthesized one.
django_testcase!(
    test_non_pk_id_still_checked_against_synthesized_id,
    r#"
from django.db import models

class Base(models.Model):
    pass

class Child(Base):
    id = models.CharField(max_length=36)  # E: `Child.id` overrides parent class `Base`
"#,
);

// Abstract models do not get an automatic `id` field, so neither they nor
// subclasses declaring their own primary key inherit one.
// https://github.com/pyrefly-org/pyrefly/issues/5899
django_testcase!(
    test_abstract_model_no_auto_id,
    r#"
from typing import Any, assert_type
from django.db import models

class Base(models.Model):
    class Meta:
        abstract = True

class Book(models.Model):
    isbn = models.CharField(max_length=13, primary_key=True)

class ChildWithCustomPk(Base):
    isbn = models.CharField(max_length=13, primary_key=True)

class DefaultChild(Base):
    name = models.CharField(max_length=100)

def f(base: Base, book: Book, child: ChildWithCustomPk, default_child: DefaultChild) -> None:
    base.id  # E: Object of class `Base` has no attribute `id`
    assert_type(base.pk, Any)
    book.id  # E: Object of class `Book` has no attribute `id`
    assert_type(book.pk, str)
    child.id  # E: Object of class `ChildWithCustomPk` has no attribute `id`
    assert_type(child.pk, str)
    assert_type(default_child.id, int)
    assert_type(default_child.pk, int)
"#,
);

django_testcase!(
    test_abstract_model_meta_inheritance_and_variants,
    r#"
from typing import Any, ClassVar, assert_type
from uuid import UUID
from django.db import models

class Base(models.Model):
    class Meta:
        abstract = True
        ordering = ["name"]

class SubAbstract(Base):
    class Meta(Base.Meta):
        abstract = True

class ConcreteInheritingMeta(Base):
    class Meta(Base.Meta):
        verbose_name = "Concrete"

class ConcreteInheritingMetaWithPk(Base):
    isbn = models.CharField(max_length=13, primary_key=True)
    class Meta(Base.Meta):
        verbose_name = "ConcreteWithPk"

class ExplicitNotAbstract(models.Model):
    class Meta:
        abstract = False

class AnnotatedAbstract(models.Model):
    class Meta:
        abstract: bool = True

class ClassVarAbstract(models.Model):
    class Meta:
        abstract: ClassVar[bool] = True

class AuditMixin(models.Model):
    created_by = models.CharField(max_length=100)
    class Meta:
        abstract = True

class UuidMixin(models.Model):
    uuid = models.UUIDField(primary_key=True)
    class Meta:
        abstract = True

class MixedCustomPk(AuditMixin, UuidMixin):
    pass

class TreeNode(models.Model):
    parent = models.ForeignKey("self", on_delete=models.CASCADE, null=True)
    class Meta:
        abstract = True

class Category(TreeNode):
    name = models.CharField(max_length=100)

SubAbstract().id  # E: Object of class `SubAbstract` has no attribute `id`
assert_type(SubAbstract().pk, Any)
assert_type(ConcreteInheritingMeta().id, int)
assert_type(ConcreteInheritingMeta().pk, int)
ConcreteInheritingMetaWithPk().id  # E: Object of class `ConcreteInheritingMetaWithPk` has no attribute `id`
assert_type(ConcreteInheritingMetaWithPk().pk, str)
assert_type(ExplicitNotAbstract().id, int)
assert_type(ExplicitNotAbstract().pk, int)
AnnotatedAbstract().id  # E: Object of class `AnnotatedAbstract` has no attribute `id`
ClassVarAbstract().id  # E: Object of class `ClassVarAbstract` has no attribute `id`
MixedCustomPk().id  # E: Object of class `MixedCustomPk` has no attribute `id`
assert_type(MixedCustomPk().pk, UUID)
TreeNode().id  # E: Object of class `TreeNode` has no attribute `id`
assert_type(TreeNode().parent_id, Any | None)
assert_type(Category().id, int)
assert_type(Category().pk, int)
assert_type(Category().parent_id, Any | None)
"#,
);
